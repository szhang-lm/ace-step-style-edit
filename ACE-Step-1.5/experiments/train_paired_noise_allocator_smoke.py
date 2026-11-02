"""Learn a 2-D source-retention map from one aligned source/target pair."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from acestep.models.common.learnable_noise_allocator import (
    LatentNoiseAllocator,
    shift_logits_to_mean,
)
from acestep.models.common.paired_noise_objective import (
    allocator_regularization,
    make_retained_start,
    paired_reconstruction_loss,
)
from experiments.paired_allocator_setup import initialize_handler, prepare_pair


def parse_args() -> argparse.Namespace:
    """Read paired-audio paths and smoke-test hyperparameters."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path)
    parser.add_argument(
        "--caption",
        default=(
            "smooth jazz, upright piano, brushed drums, double bass, warm saxophone, "
            "preserve the original singer and vocal identity, preserve the original melody, "
            "lyric order, pauses, and structure"
        ),
    )
    parser.add_argument("--vocal-language", default="en")
    parser.add_argument("--output-dir", type=Path, required=True)
    for name, kind, default in (
        ("steps", int, 30), ("chunk-frames", int, 125),
        ("budget", float, 0.078333333), ("retained-timestep", float, 0.375),
        ("learning-rate", float, 2e-3), ("seed", int, 20261017),
    ):
        parser.add_argument(f"--{name}", type=kind, default=default)
    return parser.parse_args()


def predict_velocity(decoder: torch.nn.Module, state: torch.Tensor,
                     pair: dict[str, torch.Tensor], start: int, timestep: float) -> torch.Tensor:
    """Run one frozen-DiT forward pass over a temporal chunk."""
    time = torch.full((state.shape[0],), timestep, device=state.device, dtype=state.dtype)
    output = decoder(
        hidden_states=state, timestep=time, timestep_r=time,
        attention_mask=torch.ones_like(state[..., 0]),
        encoder_hidden_states=pair["encoder"],
        encoder_attention_mask=pair["encoder_mask"],
        context_latents=pair["context"][:, start:start + state.shape[1]],
        use_cache=False,
    )
    return output[0]


def rollout(decoder: torch.nn.Module, state: torch.Tensor,
            pair: dict[str, torch.Tensor], start: int, steps: int = 8) -> torch.Tensor:
    """Run the differentiable Euler sampler used by the end-to-end paired loss."""
    for index in range(steps):
        current = 1.0 - index / steps
        velocity = predict_velocity(decoder, state, pair, start, current)
        state = state - velocity / steps
    return state


@torch.no_grad()
def evaluate(decoder: torch.nn.Module, pair: dict[str, torch.Tensor],
             retention: torch.Tensor, starts: list[int], args: argparse.Namespace) -> float:
    """Average paired flow loss over fixed held-out chunks and noises."""
    losses = []
    for index, start in enumerate(starts):
        source = pair["source"][:, start:start + args.chunk_frames]
        target = pair["target"][:, start:start + args.chunk_frames]
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        noise = torch.randn(source.shape, generator=generator).to(source)
        mask = retention[:, start:start + args.chunk_frames]
        state = make_retained_start(source, noise, mask, args.retained_timestep)
        losses.append(paired_reconstruction_loss(rollout(decoder, state, pair, start), target))
    return torch.stack(losses).mean().item()


def train(handler: object, pair: dict[str, torch.Tensor],
          args: argparse.Namespace) -> tuple[LatentNoiseAllocator, dict[str, object]]:
    """Update only the allocator through the frozen DiT paired reconstruction loss."""
    decoder = handler.model.decoder.eval()
    decoder.requires_grad_(False)
    source = pair["source"]
    mean = source.mean(dim=1, keepdim=True)
    std = source.std(dim=1, keepdim=True).clamp_min(1e-5)
    features = (source - mean) / std
    style = pair["encoder"].float().mean(dim=1).to(source)
    model = LatentNoiseAllocator(source.shape[-1], output_dim=source.shape[-1],
                                 condition_dim=style.shape[-1]).to(source.device)
    final_layer = model.network[-1]
    torch.nn.init.zeros_(final_layer.weight)
    torch.nn.init.constant_(final_layer.bias, math.log(args.budget / (1.0 - args.budget)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    blocks = list(range(0, source.shape[1] - args.chunk_frames + 1, args.chunk_frames))
    validation = [start for index, start in enumerate(blocks) if index % 5 == 4]
    training = [start for index, start in enumerate(blocks) if index % 5 != 4]
    uniform = torch.full_like(source, args.budget)
    uniform_loss = evaluate(decoder, pair, uniform, validation, args)
    curve = []
    for step in range(args.steps):
        start = training[step % len(training)]
        source_chunk = source[:, start:start + args.chunk_frames]
        target_chunk = pair["target"][:, start:start + args.chunk_frames]
        noise = torch.randn_like(source_chunk)
        retention = model(features[:, start:start + args.chunk_frames], style)
        state = make_retained_start(source_chunk, noise, retention, args.retained_timestep)
        reconstruction = paired_reconstruction_loss(
            rollout(decoder, state, pair, start), target_chunk
        )
        regularizer, terms = allocator_regularization(retention, args.budget, 50.0, 0.01)
        loss = reconstruction + regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        curve.append({"step": step, "reconstruction": reconstruction.item(),
                      "mean": retention.mean().item()})
        if step % 5 == 0 or step == args.steps - 1:
            logger.info("step={} reconstruction={:.5f} mean={:.4f} budget={:.6f}",
                        step, reconstruction.item(), retention.mean().item(),
                        terms["budget"].item())
    with torch.no_grad():
        logits = model.logits(features, style).squeeze(0).cpu()
        calibrated = shift_logits_to_mean(logits, args.budget).unsqueeze(0).to(source)
    learned_loss = evaluate(decoder, pair, calibrated, validation, args)
    report = {
        "uniform_validation_loss": uniform_loss, "learned_validation_loss": learned_loss,
        "relative_improvement": (uniform_loss - learned_loss) / uniform_loss,
        "mask_mean": calibrated.mean().item(),
        "mean_channel_std": calibrated.std(dim=-1).mean().item(),
        "mean_temporal_std": calibrated.std(dim=1).mean().item(),
        "validation_starts": validation, "curve": curve,
    }
    model.normalization_mean, model.normalization_std = mean.cpu(), std.cpu()
    return model, {**report, "mask": calibrated.squeeze(0).cpu()}


def main() -> None:
    """Run paired training and save the learned deployable mask and metrics."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    handler = initialize_handler()
    pair = prepare_pair(handler, args)
    model, result = train(handler, pair, args)
    mask = result.pop("mask")
    np.save(args.output_dir / "paired_learned_mask.npy", mask.numpy().astype(np.float32))
    torch.save({"model": model.state_dict(), "mean": model.normalization_mean,
                "std": model.normalization_std}, args.output_dir / "paired_allocator.pt")
    report = {**result, "source": str(args.source), "target": str(args.target),
              "target_role": "loss_only", "steps": args.steps, "budget": args.budget,
              "objective": "eight_step_latent_reconstruction",
              "retained_timestep": args.retained_timestep,
              "parameters": sum(parameter.numel() for parameter in model.parameters())}
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("paired smoke test saved to {}", args.output_dir)


if __name__ == "__main__":
    main()
