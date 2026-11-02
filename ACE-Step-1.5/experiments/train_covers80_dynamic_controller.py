"""Train one shared dynamic source-path controller on the full Covers80 corpus."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch
from loguru import logger

from acestep.models.common.dynamic_noise_controller import DynamicNoiseController
from experiments.dynamic_controller_rollout import (
    dynamic_regularization,
    dynamic_rollout,
    target_loss,
)
from experiments.paired_allocator_setup import initialize_handler


def parse_args() -> argparse.Namespace:
    """Read tensor index, optimizer settings, and output location."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--chunk-frames", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--total-budget", type=float, default=0.078333333)
    parser.add_argument("--seed", type=int, default=20261018)
    return parser.parse_args()


def _load_pair(record: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    """Load one cached direction and move its tensors onto the training device."""
    cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
    return {name: tensor.to(device) for name, tensor in cached.items()}


class _ConstantController(torch.nn.Module):
    """Constant-injection baseline with the dynamic-controller interface."""

    def __init__(self, value: float) -> None:
        """Store the fixed per-step injection strength."""
        super().__init__()
        self.value = value

    def forward(self, current: torch.Tensor, *_: object) -> torch.Tensor:
        """Return the same source-path injection gate for every latent cell."""
        return torch.full_like(current, self.value)


@torch.no_grad()
def evaluate(
    decoder: torch.nn.Module,
    controller: torch.nn.Module,
    records: list[dict[str, object]],
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    """Average deterministic latent loss over song-disjoint records."""
    controller.eval()
    losses = []
    for index, record in enumerate(records):
        pair = _load_pair(record, device)
        length = pair["source"].shape[1]
        start = max(0, (length - args.chunk_frames) // 2)
        source = pair["source"][:, start:start + args.chunk_frames]
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        noise = torch.randn(source.shape, generator=generator).to(source)
        output, _ = dynamic_rollout(decoder, controller, pair, start, noise)
        target = pair["target"][:, start:start + args.chunk_frames]
        losses.append(target_loss(output, target).item())
        del pair
    return sum(losses) / len(losses)


def _build_controller(pair: dict[str, torch.Tensor], budget: float) -> DynamicNoiseController:
    """Construct a 4-layer controller initialized as a low-strength injection."""
    model = DynamicNoiseController(
        latent_dim=pair["source"].shape[-1],
        condition_dim=pair["encoder"].shape[-1],
        hidden_dim=256,
        layers=4,
        heads=8,
        time_dim=64,
    ).to(pair["source"].device)
    initial = budget / 7.0
    torch.nn.init.zeros_(model.output_projection.weight)
    torch.nn.init.constant_(model.output_projection.bias, math.log(initial / (1.0 - initial)))
    return model


def _cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy model weights to CPU for portable checkpoints."""
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def main() -> None:
    """Train, checkpoint, and compare against the unmodified ACE path."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    records = json.loads(args.index.read_text(encoding="utf-8"))
    train_records = [record for record in records if record["split"] == "train"]
    validation = [record for record in records if record["split"] == "validation"]
    test_records = [record for record in records if record["split"] == "test"]
    handler = initialize_handler()
    decoder = handler.model.decoder.eval()
    decoder.requires_grad_(False)
    device = next(decoder.parameters()).device
    sample = _load_pair(train_records[0], device)
    controller = _build_controller(sample, args.total_budget)
    del sample
    optimizer = torch.optim.AdamW(
        controller.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    no_injection = evaluate(
        decoder, _ConstantController(0.0), validation, args, device
    )
    uniform = evaluate(
        decoder,
        _ConstantController(args.total_budget / 7.0),
        validation,
        args,
        device,
    )
    curve = []
    epoch_records = train_records.copy()
    for step in range(args.steps):
        if step % len(train_records) == 0:
            random.shuffle(epoch_records)
        record = epoch_records[step % len(epoch_records)]
        pair = _load_pair(record, device)
        length = pair["source"].shape[1]
        maximum = max(0, length - args.chunk_frames)
        start = random.randrange(0, maximum + 1) if maximum else 0
        source = pair["source"][:, start:start + args.chunk_frames]
        noise = torch.randn_like(source)
        output, gates = dynamic_rollout(decoder, controller, pair, start, noise)
        target = pair["target"][:, start:start + args.chunk_frames]
        reconstruction = target_loss(output, target)
        regularizer, terms = dynamic_regularization(gates, args.total_budget)
        quality = max(0.1, float(record["quality_weight"]))
        loss = quality * reconstruction + regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
        optimizer.step()
        curve.append({"step": step, "reconstruction": reconstruction.item(),
                      "gate_sum": gates.mean(dim=(1, 2, 3)).sum().item()})
        if step % 10 == 0 or step == args.steps - 1:
            logger.info("step={} song={} reconstruction={:.5f} gate_sum={:.4f}",
                        step, record["song"], reconstruction.item(),
                        curve[-1]["gate_sum"])
        if (step + 1) % 100 == 0:
            torch.save(_cpu_state(controller), args.output_dir / "controller_latest.pt")
        del pair, output, gates, loss
    learned = evaluate(decoder, controller, validation, args, device)
    test_loss = evaluate(decoder, controller, test_records, args, device)
    checkpoint = {
        "model": _cpu_state(controller),
        "config": {"latent_dim": controller.latent_dim,
                   "condition_dim": controller.condition_projection.in_features,
                   "hidden_dim": 256, "layers": 4, "heads": 8, "time_dim": 64},
    }
    torch.save(checkpoint, args.output_dir / "dynamic_controller.pt")
    report = {"train_directions": len(train_records),
              "validation_directions": len(validation), "steps": args.steps,
              "parameters": sum(p.numel() for p in controller.parameters()),
              "test_directions": len(test_records),
              "no_injection_validation_loss": no_injection,
              "uniform_validation_loss": uniform,
              "learned_validation_loss": learned, "learned_test_loss": test_loss,
              "relative_improvement_vs_uniform": (uniform - learned) / uniform,
              "curve": curve}
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
