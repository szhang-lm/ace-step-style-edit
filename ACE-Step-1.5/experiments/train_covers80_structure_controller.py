"""Train the dynamic controller with structure-level (SSM) supervision instead of raw latent MSE.

Raw latent MSE failed because covers do not match point-by-point. Here the controller
must keep the song's self-similarity structure (shared by original and real cover) and
make the output's structure closer to its own cover than to other songs' covers, under
the same cumulative injection budget.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger

from experiments.dynamic_controller_rollout import dynamic_regularization, dynamic_rollout
from experiments.paired_allocator_setup import initialize_handler
from experiments.train_covers80_dynamic_controller import (
    _ConstantController,
    _build_controller,
    _cpu_state,
    _load_pair,
)


def parse_args() -> argparse.Namespace:
    """Read tensor index, loss weights, and output location."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--total-budget", type=float, default=0.078333333)
    parser.add_argument("--segment", type=int, default=5)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261018)
    return parser.parse_args()


def latent_ssm(latent: torch.Tensor, segment: int) -> torch.Tensor:
    """Self-similarity of smoothed, channel-centered latent segments: [B, S, S]."""
    x = latent.float()
    x = x - x.mean(dim=1, keepdim=True)
    x = F.avg_pool1d(x.transpose(1, 2), segment, segment).transpose(1, 2)
    x = F.normalize(x, dim=-1)
    return x @ x.transpose(1, 2)


def ssm_corr(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of off-diagonal SSM entries; broadcasts over leading dims."""
    size = first.shape[-1]
    keep = ~torch.eye(size, dtype=torch.bool, device=first.device)
    a = first[..., keep]
    b = second[..., keep]
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)


def structure_loss(
    output: torch.Tensor,
    pair: dict[str, torch.Tensor],
    bank: torch.Tensor,
    own: int,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Keep source/cover structure and prefer the own cover over other songs' covers."""
    out = latent_ssm(output, args.segment)
    src = latent_ssm(pair["source"], args.segment)
    tgt = latent_ssm(pair["target"], args.segment)
    corr_src = ssm_corr(out, src).mean()
    corr_tgt = ssm_corr(out, tgt).mean()
    logits = (ssm_corr(out, bank) / args.temperature).unsqueeze(0)
    contrast = F.cross_entropy(logits, torch.tensor([own], device=logits.device))
    loss = (1.0 - corr_src) + (1.0 - corr_tgt) + args.contrast_weight * contrast
    return loss, {"corr_src": corr_src.item(), "corr_tgt": corr_tgt.item(),
                  "contrast": contrast.item()}


@torch.no_grad()
def target_bank(records: list[dict[str, object]], segment: int) -> torch.Tensor:
    """Precompute one real-cover SSM per song (records ordered by ``song_order``)."""
    ssms = []
    for record in _first_per_song(records):
        cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        ssms.append(latent_ssm(cached["target"], segment)[0])
    return torch.stack(ssms)


def _first_per_song(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """One record per song, in first-appearance order (genre variants share a target)."""
    seen: dict[str, dict[str, object]] = {}
    for record in records:
        seen.setdefault(str(record["song"]), record)
    return list(seen.values())


def song_order(records: list[dict[str, object]]) -> list[str]:
    """Song names in the same order as ``target_bank`` rows."""
    return [str(r["song"]) for r in _first_per_song(records)]


@torch.no_grad()
def evaluate(decoder, controller, records, bank, args, device) -> dict[str, float]:
    """Average structure metrics over song-disjoint records with fixed noise."""
    controller.eval()
    totals = {"loss": 0.0, "corr_src": 0.0, "corr_tgt": 0.0, "contrast": 0.0}
    for index, record in enumerate(records):
        pair = _load_pair(record, device)
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        noise = torch.randn(pair["source"].shape, generator=generator).to(pair["source"])
        output, _ = dynamic_rollout(decoder, controller, pair, 0, noise)
        own = song_order(records).index(str(record["song"]))
        loss, terms = structure_loss(output, pair, bank, own, args)
        totals["loss"] += loss.item()
        for name, value in terms.items():
            totals[name] += value
        del pair, output
    controller.train()
    return {name: value / len(records) for name, value in totals.items()}


def main() -> None:
    """Train with structure loss and compare against no/uniform injection."""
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
    controller = _build_controller(sample, args.total_budget)
    del sample
    optimizer = torch.optim.AdamW(controller.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    baselines = {
        "none": evaluate(decoder, _ConstantController(0.0), validation, val_bank, args, device),
        "uniform": evaluate(decoder, _ConstantController(args.total_budget / 7.0),
                            validation, val_bank, args, device),
    }
    logger.info("baselines: {}", baselines)
    curve = []
    order = list(range(len(train_records)))
    for step in range(args.steps):
        if step % len(order) == 0:
            random.shuffle(order)
        record = train_records[order[step % len(order)]]
        own = train_songs.index(str(record["song"]))
        pair = _load_pair(record, device)
        noise = torch.randn_like(pair["source"])
        output, gates = dynamic_rollout(decoder, controller, pair, 0, noise)
        structure, terms = structure_loss(output, pair, train_bank, own, args)
        regularizer, _ = dynamic_regularization(gates, args.total_budget)
        quality = max(0.1, float(record["quality_weight"]))
        loss = quality * structure + regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
        optimizer.step()
        terms["gate_sum"] = gates.mean(dim=(1, 2, 3)).sum().item()
        curve.append({"step": step, **terms})
        if step % 10 == 0 or step == args.steps - 1:
            logger.info("step={} song={} {}", step, record["song"],
                        {k: round(v, 4) for k, v in terms.items()})
        if (step + 1) % 100 == 0:
            torch.save(_cpu_state(controller), args.output_dir / "controller_latest.pt")
        del pair, output, gates, loss
    learned = evaluate(decoder, controller, validation, val_bank, args, device)
    checkpoint = {
        "model": _cpu_state(controller),
        "config": {"latent_dim": controller.latent_dim,
                   "condition_dim": controller.condition_projection.in_features,
                   "hidden_dim": 256, "layers": 4, "heads": 8, "time_dim": 64},
    }
    torch.save(checkpoint, args.output_dir / "dynamic_controller.pt")
    report = {"steps": args.steps, "args": {k: str(v) for k, v in vars(args).items()},
              "validation": {**baselines, "learned": learned}, "curve": curve}
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("validation: {}", report["validation"])


if __name__ == "__main__":
    main()
