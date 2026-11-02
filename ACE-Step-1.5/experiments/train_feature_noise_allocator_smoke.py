"""Train a time-by-feature noise allocator on one decomposed song."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from acestep.handler import AceStepHandler
from acestep.models.common.learnable_noise_allocator import (
    LatentNoiseAllocator,
    shift_logits_to_frame_means,
    shift_logits_to_mean,
)


def parse_args() -> argparse.Namespace:
    """Read audio paths and smoke-test settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--vocals", type=Path, required=True)
    parser.add_argument("--accompaniment", type=Path, required=True)
    parser.add_argument("--vocal-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--temporal-prior",
        type=Path,
        help="optional successful 1-D mask whose per-frame budget is preserved",
    )
    parser.add_argument("--budget", type=float, default=0.078333333)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261017)
    return parser.parse_args()


def initialize_handler() -> AceStepHandler:
    """Initialize one MPS handler shared by all three VAE encodes."""
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(Path(__file__).resolve().parents[1]),
        config_path="acestep-v15-turbo",
        device="mps",
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        use_mlx_dit=False,
    )
    if not ok:
        raise RuntimeError(status)
    return handler


def encode(handler: AceStepHandler, path: Path) -> torch.Tensor:
    """Encode one 48 kHz waveform as ``[1, time, channels]`` latents."""
    audio = handler.process_src_audio(str(path))
    with handler._load_model_context("vae"):
        latent = handler._encode_audio_to_latents(audio)
    return latent.detach().float().unsqueeze(0)


def build_teacher(
    mixture: torch.Tensor,
    vocals: torch.Tensor,
    accompaniment: torch.Tensor,
    vocal_frames: torch.Tensor,
) -> torch.Tensor:
    """Estimate per-cell vocal dominance from separated-stem latent changes."""
    vocal_effect = (mixture - accompaniment).abs()
    accompaniment_effect = (mixture - vocals).abs()
    dominance = vocal_effect / (vocal_effect + accompaniment_effect + 1e-5)
    return dominance * vocal_frames.view(1, -1, 1)


def split_frames(frame_count: int, chunk_size: int = 125) -> tuple[torch.Tensor, torch.Tensor]:
    """Hold out every fifth five-second chunk for validation."""
    chunks = torch.arange(frame_count) // chunk_size
    validation = chunks.remainder(5).eq(4)
    return ~validation, validation


def correlation(left: torch.Tensor, right: torch.Tensor) -> float:
    """Return Pearson correlation for flattened tensors."""
    left = left.flatten() - left.mean()
    right = right.flatten() - right.mean()
    denominator = left.norm() * right.norm()
    return (left @ right / denominator.clamp_min(1e-8)).item()


def train(
    mixture: torch.Tensor,
    teacher: torch.Tensor,
    steps: int,
) -> tuple[LatentNoiseAllocator, torch.Tensor, dict[str, float]]:
    """Fit a channel-resolved allocator and report held-out reconstruction."""
    mean = mixture.mean(dim=1, keepdim=True)
    std = mixture.std(dim=1, keepdim=True).clamp_min(1e-5)
    features = (mixture - mean) / std
    train_frames, validation_frames = split_frames(mixture.shape[1])
    train_frames = train_frames.to(mixture.device)
    validation_frames = validation_frames.to(mixture.device)
    model = LatentNoiseAllocator(
        latent_dim=mixture.shape[-1], output_dim=mixture.shape[-1]
    ).to(mixture.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for step in range(steps):
        logits = model.logits(features)
        loss = F.binary_cross_entropy_with_logits(
            logits[:, train_frames], teacher[:, train_frames]
        )
        probabilities = torch.sigmoid(logits)
        loss = loss + 0.01 * (probabilities[:, 1:] - probabilities[:, :-1]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            logger.info("step={} loss={:.5f}", step, loss.item())
    with torch.no_grad():
        logits = model.logits(features).squeeze(0)
        probabilities = torch.sigmoid(logits)
    validation_prediction = probabilities[validation_frames]
    validation_target = teacher.squeeze(0)[validation_frames]
    report = {
        "validation_mae": F.l1_loss(validation_prediction, validation_target).item(),
        "validation_correlation": correlation(validation_prediction, validation_target),
        "raw_mean": probabilities.mean().item(),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    return model, logits.cpu(), report


def main() -> None:
    """Train the allocator and save a deployable ``[time, channel]`` mask."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    handler = initialize_handler()
    mixture = encode(handler, args.source)
    vocals = encode(handler, args.vocals)
    accompaniment = encode(handler, args.accompaniment)
    vocal_mask = torch.from_numpy(np.load(args.vocal_mask).astype(np.float32)).to(mixture.device)
    teacher = build_teacher(mixture, vocals, accompaniment, vocal_mask)
    model, logits, report = train(mixture, teacher, args.steps)
    if args.temporal_prior is None:
        calibrated = shift_logits_to_mean(logits, args.budget)
    else:
        prior = torch.from_numpy(
            np.load(args.temporal_prior).astype(np.float32).reshape(-1)
        )
        calibrated = shift_logits_to_frame_means(logits, prior)
    learned = calibrated.numpy().astype(np.float32)
    np.save(args.output_dir / "learned_mask_3000x64.npy", learned)
    torch.save(model.state_dict(), args.output_dir / "allocator.pt")
    report.update({
        "mask_shape": list(learned.shape),
        "learned_mean": float(learned.mean()),
        "mean_channel_std": float(learned.std(axis=1).mean()),
        "mean_temporal_std": float(learned.std(axis=0).mean()),
        "budget": args.budget,
        "temporal_prior": str(args.temporal_prior) if args.temporal_prior else None,
        "max_frame_budget_error": (
            float(np.max(np.abs(learned.mean(axis=1) - prior.numpy())))
            if args.temporal_prior else None
        ),
        "steps": args.steps,
    })
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("saved 2-D mask with shape {} and mean {:.4f}", learned.shape, learned.mean())


if __name__ == "__main__":
    main()
