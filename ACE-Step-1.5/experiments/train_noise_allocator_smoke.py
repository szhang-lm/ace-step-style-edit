"""Train a tiny latent noise allocator as a same-song proof of concept."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from acestep.handler import AceStepHandler
from acestep.models.common.learnable_noise_allocator import (
    LatentNoiseAllocator,
    shift_logits_to_mean,
    top_budget_mask,
)


def parse_args() -> argparse.Namespace:
    """Parse smoke-test paths and training hyperparameters."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--teacher-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument(
        "--output-budget",
        type=float,
        default=None,
        help="mean retention strength; defaults to the teacher-mask mean",
    )
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def encode_source(source: Path, device: str) -> torch.Tensor:
    """Load ACE and encode one source waveform to VAE latent frames."""
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=Path(__file__).resolve().parents[1],
        config_path="acestep-v15-turbo",
        device=device,
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        use_mlx_dit=False,
    )
    if not ok:
        raise RuntimeError(status)
    audio = handler.process_src_audio(str(source))
    with handler._load_model_context("vae"):
        latents = handler._encode_audio_to_latents(audio)
    return latents.detach().float().unsqueeze(0)


def split_frames(frame_count: int, chunk_size: int = 125) -> tuple[torch.Tensor, torch.Tensor]:
    """Make interleaved train/validation masks from fixed temporal chunks."""
    chunks = torch.arange(frame_count) // chunk_size
    validation = chunks.remainder(5).eq(4)
    return ~validation, validation


def classification_metrics(scores: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Measure top-budget localization quality for a continuous mask."""
    positive_count = max(1, int(target.sum().item()))
    indices = torch.topk(scores.flatten(), k=positive_count).indices
    prediction = torch.zeros_like(scores.flatten(), dtype=torch.bool)
    prediction[indices] = True
    truth = target.flatten().bool()
    true_positive = (prediction & truth).sum().item()
    precision = true_positive / prediction.sum().item()
    recall = true_positive / truth.sum().item()
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(precision + recall, 1e-8),
        "iou": true_positive / max((prediction | truth).sum().item(), 1),
    }


def train_allocator(
    latents: torch.Tensor,
    teacher: torch.Tensor,
    steps: int,
    learning_rate: float,
) -> tuple[LatentNoiseAllocator, dict[str, float]]:
    """Fit the allocator while withholding every fifth temporal chunk."""
    mean = latents.mean(dim=1, keepdim=True)
    std = latents.std(dim=1, keepdim=True).clamp_min(1e-5)
    normalized = (latents - mean) / std
    train_frames, validation_frames = split_frames(latents.shape[1])
    train_frames = train_frames.to(latents.device)
    validation_frames = validation_frames.to(latents.device)
    model = LatentNoiseAllocator(latent_dim=latents.shape[-1]).to(latents.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    pos_weight = teacher[train_frames].eq(0).sum() / teacher[train_frames].sum().clamp_min(1)
    for step in range(steps):
        logits = model.logits(normalized).squeeze(0).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_frames], teacher[train_frames], pos_weight=pos_weight
        )
        probabilities = torch.sigmoid(logits)
        loss = loss + 0.02 * (probabilities[1:] - probabilities[:-1]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == steps - 1:
            logger.info("step={} loss={:.5f}", step, loss.item())
    with torch.no_grad():
        logits = model.logits(normalized).squeeze()
        raw = torch.sigmoid(logits)
    metrics = {
        **{f"all_{key}": value for key, value in classification_metrics(raw, teacher).items()},
        **{
            f"validation_{key}": value
            for key, value in classification_metrics(raw[validation_frames], teacher[validation_frames]).items()
        },
        "teacher_mean": teacher.mean().item(),
        "raw_mean": raw.mean().item(),
    }
    model.normalization_mean = mean.detach().cpu()
    model.normalization_std = std.detach().cpu()
    return model, {**metrics, "logits": logits.detach().cpu()}


def main() -> None:
    """Run training and save a deployable continuous mask plus report."""
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    latents = encode_source(args.source, args.device)
    teacher_array = np.load(args.teacher_mask).astype(np.float32).reshape(-1)
    if latents.shape[1] != teacher_array.size:
        raise ValueError(f"latent frames {latents.shape[1]} != mask frames {teacher_array.size}")
    teacher = torch.from_numpy(teacher_array).to(latents.device)
    model, result = train_allocator(latents, teacher, args.steps, args.learning_rate)
    logits = result.pop("logits")
    output_budget = args.output_budget or result["teacher_mean"]
    learned = shift_logits_to_mean(logits, output_budget).numpy()
    learned_binary = top_budget_mask(logits, output_budget).numpy()
    np.save(args.output_dir / "learned_mask_3000.npy", learned.astype(np.float32))
    np.save(
        args.output_dir / "learned_mask_binary_3000.npy",
        learned_binary.astype(np.float32),
    )
    torch.save({"model": model.state_dict(), "mean": model.normalization_mean,
                "std": model.normalization_std}, args.output_dir / "allocator.pt")
    report = {**result, "parameters": sum(p.numel() for p in model.parameters()),
              "source": str(args.source), "teacher_mask": str(args.teacher_mask),
              "learned_mean": float(learned.mean()), "output_budget": output_budget,
              "steps": args.steps,
              "seed": args.seed}
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("saved learned mask and report to {}", args.output_dir)


if __name__ == "__main__":
    main()
