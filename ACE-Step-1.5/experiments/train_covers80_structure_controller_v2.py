"""Structure-loss controller, v2: diagnose and fix the collapse to 64 constants.

The v1 controller (train_covers80_structure_controller.py) ended up emitting the
same 64 channel gates for every song, frame and sampler step: the pooled style
condition and residual biases form a large time-constant hidden component that
drowns the source-dependent part. This script trains three arms under the same
structure loss so the collapse can be separated from the architecture:

- ``orig``:  the v1 controller, optionally with smoothing switched off;
- ``v2``:    normalized inputs, zero-initialized FiLM style condition, and an
             output head split into a time-centered local branch plus a global
             branch, so per-frame variation cannot be drowned by the mean;
- ``const``: 64 learnable channel logits, i.e. what v1 collapsed to.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from loguru import logger
from torch import nn

from acestep.models.common.dynamic_noise_controller import timestep_embedding
from experiments.dynamic_controller_rollout import dynamic_rollout
from experiments.paired_allocator_setup import initialize_handler
from experiments.train_covers80_dynamic_controller import (
    _ConstantController,
    _build_controller,
    _cpu_state,
    _load_pair,
)
from experiments.train_covers80_structure_controller import (
    song_order,
    structure_loss,
    target_bank,
)


def parse_args() -> argparse.Namespace:
    """Read arm, loss weights, and output location."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=["orig", "v2", "const"], default="v2")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--total-budget", type=float, default=2.1)
    parser.add_argument("--smooth-weight", type=float, default=0.0)
    parser.add_argument("--segment", type=int, default=5)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261018)
    return parser.parse_args()


class ControllerV2(nn.Module):
    """Time-by-channel gate whose per-frame branch is isolated from the global mean."""

    def __init__(self, latent_dim: int, condition_dim: int, initial: float,
                 hidden_dim: int = 256, layers: int = 4, heads: int = 8,
                 time_dim: int = 64) -> None:
        """Build normalized inputs, FiLM condition, and a local/global output head."""
        super().__init__()
        self.latent_dim = latent_dim
        self.time_dim = time_dim
        self.input_norms = nn.ModuleList(nn.LayerNorm(latent_dim) for _ in range(3))
        self.input_projection = nn.Linear(latent_dim * 3 + time_dim, hidden_dim)
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.film = nn.Linear(condition_dim, hidden_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers,
                                                 enable_nested_tensor=False)
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.local_head = nn.Linear(hidden_dim, latent_dim)
        self.global_head = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.local_head.weight)
        nn.init.zeros_(self.local_head.bias)
        nn.init.zeros_(self.global_head.weight)
        nn.init.constant_(self.global_head.bias, math.log(initial / (1.0 - initial)))

    def forward(self, current: torch.Tensor, source: torch.Tensor,
                timestep: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Return injection strengths in ``[0, 1]`` with shape [B, T, C]."""
        delta = torch.diff(source, dim=1, prepend=source[:, :1])
        parts = [norm(x) for norm, x in zip(self.input_norms, (current, source, delta))]
        time = timestep_embedding(timestep.to(current.dtype), self.time_dim)
        parts.append(time[:, None, :].expand(-1, current.shape[1], -1))
        hidden = self.input_projection(torch.cat(parts, dim=-1))
        scale, shift = self.film(self.condition_norm(condition)).chunk(2, dim=-1)
        hidden = hidden * (1.0 + scale[:, None]) + shift[:, None]
        hidden = self.transformer(hidden)
        mean = hidden.mean(dim=1, keepdim=True)
        local = self.local_head(self.local_norm(hidden - mean))
        return torch.sigmoid(local + self.global_head(mean))


class ChannelConstant(nn.Module):
    """64 learnable channel gates shared by every song, frame and step."""

    def __init__(self, latent_dim: int, initial: float) -> None:
        """Start from the uniform per-step budget."""
        super().__init__()
        self.logits = nn.Parameter(
            torch.full((latent_dim,), math.log(initial / (1.0 - initial))))

    def forward(self, current: torch.Tensor, *_: object) -> torch.Tensor:
        """Broadcast the channel gates over batch and time."""
        return torch.sigmoid(self.logits).to(current.dtype).expand_as(current)


def build(arch: str, pair: dict[str, torch.Tensor], budget: float) -> nn.Module:
    """Create the requested controller on the pair's device."""
    initial = budget / 7.0
    if arch == "orig":
        return _build_controller(pair, budget)
    if arch == "const":
        return ChannelConstant(pair["source"].shape[-1], initial).to(pair["source"].device)
    return ControllerV2(pair["source"].shape[-1], pair["encoder"].shape[-1],
                        initial).to(pair["source"].device)


def regularization(gates: torch.Tensor, budget: float,
                   smooth_weight: float) -> torch.Tensor:
    """Budget penalty plus optional temporal/step smoothness."""
    cumulative = gates.mean(dim=(1, 2, 3)).sum()
    temporal = (gates[:, :, 1:] - gates[:, :, :-1]).abs().mean()
    stepwise = (gates[1:] - gates[:-1]).abs().mean()
    return 50.0 * (cumulative - budget).square() + smooth_weight * (temporal + stepwise)


def gate_stats(gates: torch.Tensor) -> dict[str, float]:
    """Spread of the gate over time, channels and sampler steps (gates: [S,B,T,C])."""
    g = gates.float()[:, 0]
    return {
        "time_std": g.mean(dim=2).std(dim=1).mean().item(),
        "channel_std": g.mean(dim=1).std(dim=1).mean().item(),
        "step_std": g.mean(dim=(1, 2)).std().item(),
        "gate_sum": g.mean(dim=(1, 2)).sum().item(),
    }


@torch.no_grad()
def evaluate(decoder, controller, records, bank, args, device) -> dict[str, object]:
    """Structure metrics, gate spread, and cross-song gate difference."""
    controller.eval()
    names = song_order(records)
    totals: dict[str, float] = {}
    profiles = []
    for index, record in enumerate(records):
        pair = _load_pair(record, device)
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        noise = torch.randn(pair["source"].shape, generator=generator).to(pair["source"])
        output, gates = dynamic_rollout(decoder, controller, pair, 0, noise)
        loss, terms = structure_loss(output, pair, bank, names.index(str(record["song"])), args)
        terms = {"loss": loss.item(), **terms, **gate_stats(gates)}
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + value
        profiles.append(gates.float()[:, 0].mean(dim=(0, 1)))
        del pair, output, gates
    controller.train()
    result: dict[str, object] = {k: v / len(records) for k, v in totals.items()}
    stack = torch.stack(profiles)
    result["cross_song_channel_std"] = stack.std(dim=0).mean().item()
    return result


def main() -> None:
    """Train one arm and report structure metrics plus gate spread."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    records = json.loads(args.index.read_text(encoding="utf-8"))
    train_records = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    handler = initialize_handler()
    decoder = handler.model.decoder.eval()
    decoder.requires_grad_(False)
    device = next(decoder.parameters()).device
    train_bank = target_bank(train_records, args.segment).to(device)
    train_songs = song_order(train_records)
    val_bank = target_bank(validation, args.segment).to(device)
    sample = _load_pair(train_records[0], device)
    controller = build(args.arch, sample, args.total_budget)
    del sample
    optimizer = torch.optim.AdamW(controller.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    baseline = evaluate(decoder, _ConstantController(args.total_budget / 7.0),
                        validation, val_bank, args, device)
    logger.info("uniform: {}", baseline)
    curve = []
    order = list(range(len(train_records)))
    for step in range(args.steps):
        if step % len(order) == 0:
            random.shuffle(order)
        record = train_records[order[step % len(order)]]
        pair = _load_pair(record, device)
        noise = torch.randn_like(pair["source"])
        output, gates = dynamic_rollout(decoder, controller, pair, 0, noise)
        structure, terms = structure_loss(output, pair, train_bank,
                                          train_songs.index(str(record["song"])), args)
        quality = max(0.1, float(record["quality_weight"]))
        loss = quality * structure + regularization(gates, args.total_budget,
                                                    args.smooth_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
        optimizer.step()
        terms.update(gate_stats(gates.detach()))
        curve.append({"step": step, **terms})
        if step % 10 == 0 or step == args.steps - 1:
            logger.info("step={} {}", step, {k: round(v, 4) for k, v in terms.items()})
        del pair, output, gates, loss
    learned = evaluate(decoder, controller, validation, val_bank, args, device)
    torch.save({"model": _cpu_state(controller), "arch": args.arch},
               args.output_dir / "controller.pt")
    report = {"args": {k: str(v) for k, v in vars(args).items()},
              "validation": {"uniform": baseline, "learned": learned}, "curve": curve}
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("validation learned: {}", learned)


if __name__ == "__main__":
    main()
