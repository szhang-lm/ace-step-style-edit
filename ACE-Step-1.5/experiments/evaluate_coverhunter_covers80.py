"""Evaluate pretrained CoverHunter embeddings on aligned Covers80 clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger


def parse_args() -> argparse.Namespace:
    """Read CoverHunter, corpus, and output locations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverhunter-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def _coverhunter_api(root: Path) -> tuple[object, object, object, object]:
    """Import the official model and feature functions from a local checkout."""
    sys.path.insert(0, str(root))
    from src.cqt import PyCqt, shorter
    from src.model import Model
    from src.utils import load_hparams

    return PyCqt, shorter, Model, load_hparams


def _feature(path: Path, extractor: object, shorter: object) -> torch.Tensor:
    """Extract the CQT representation expected by pretrained CoverHunter."""
    audio, _ = librosa.load(path, sr=16000, mono=True)
    audio = audio / max(0.001, float(np.max(np.abs(audio)))) * 0.999
    cqt = extractor.compute_cqt(signal_float=audio, feat_dim_first=False)
    return torch.from_numpy(shorter(cqt, 3)).float()


@torch.inference_mode()
def _embed(
    model: torch.nn.Module,
    features: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute normalized embeddings in fixed-size batches."""
    outputs = []
    for start in range(0, len(features), batch_size):
        batch = torch.stack(features[start:start + batch_size]).to(device)
        outputs.append(torch.nn.functional.normalize(model(batch), dim=-1).cpu())
    return torch.cat(outputs)


def _metrics(similarity: torch.Tensor) -> dict[str, object]:
    """Calculate retrieval ranks and positive-vs-negative separation."""
    count = similarity.shape[0]
    matched = similarity.diag()
    mismatched = similarity[~torch.eye(count, dtype=torch.bool)]
    ranks = [1 + int((similarity[index] > similarity[index, index]).sum())
             for index in range(count)]
    auc = ((matched[:, None] > mismatched[None, :]).float().mean()
           + 0.5 * (matched[:, None] == mismatched[None, :]).float().mean())
    return {
        "pair_count": count,
        "matched_similarity": float(matched.mean()),
        "mismatched_similarity": float(mismatched.mean()),
        "similarity_gap": float(matched.mean() - mismatched.mean()),
        "roc_auc": float(auc),
        "mean_rank": sum(ranks) / count,
        "median_rank": float(np.median(ranks)),
        "mean_reciprocal_rank": sum(1.0 / rank for rank in ranks) / count,
        "top_1": sum(rank == 1 for rank in ranks),
        "top_5": sum(rank <= 5 for rank in ranks),
        "top_10": sum(rank <= 10 for rank in ranks),
        "ranks": ranks,
    }


def _plot(similarity: torch.Tensor, metrics: dict[str, object], output: Path) -> None:
    """Render retrieval heatmap, score distributions, and rank histogram."""
    count = similarity.shape[0]
    matched = similarity.diag().numpy()
    mismatched = similarity[~torch.eye(count, dtype=torch.bool)].numpy()
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    image = axes[0].imshow(similarity.numpy(), cmap="viridis", vmin=-1, vmax=1)
    axes[0].scatter(range(count), range(count), s=5, c="red", label="correct pair")
    axes[0].set(title="CoverHunter retrieval matrix", xlabel="cover", ylabel="source")
    axes[0].legend(loc="lower right")
    plt.colorbar(image, ax=axes[0], fraction=0.046, pad=0.03)
    axes[1].hist(mismatched, bins=45, density=True, alpha=0.65, label="mismatched")
    axes[1].hist(matched, bins=18, density=True, alpha=0.75, label="matched")
    axes[1].set(title="Embedding similarity", xlabel="cosine similarity")
    axes[1].legend()
    axes[2].hist(metrics["ranks"], bins=np.arange(1, 82, 5), color="tab:green")
    axes[2].axvline(40.5, color="black", linestyle="--", label="random mean")
    axes[2].set(title="Correct-cover rank", xlabel="rank (lower is better)")
    axes[2].legend()
    figure.suptitle(
        f"CoverHunter: AUC {metrics['roc_auc']:.3f}, Top-1 {metrics['top_1']}/80, "
        f"Top-10 {metrics['top_10']}/80",
        fontsize=14,
    )
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    """Extract embeddings, evaluate retrieval, and save evidence artifacts."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    PyCqt, shorter, Model, load_hparams = _coverhunter_api(args.coverhunter_root)
    records = json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]
    extractor = PyCqt(sample_rate=16000, hop_size=0.04)
    source_features, target_features = [], []
    for index, record in enumerate(records):
        source_features.append(_feature(args.audio_root / record["version_a"], extractor, shorter))
        target_features.append(_feature(args.audio_root / record["version_b"], extractor, shorter))
        logger.info("features {}/{}: {}", index + 1, len(records), record["song"])
    hp = load_hparams(str(args.model_dir / "config/hparams.yaml"))
    model = Model(hp)
    model.load_model_parameters(str(args.model_dir / "pt_model"), device="cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()
    sources = _embed(model, source_features, args.batch_size, device)
    targets = _embed(model, target_features, args.batch_size, device)
    similarity = sources @ targets.T
    metrics = _metrics(similarity)
    metrics["device"] = str(device)
    metrics["songs"] = [record["song"] for record in records]
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"source": sources, "target": targets, "similarity": similarity},
               args.output_dir / "embeddings.pt")
    _plot(similarity, metrics, args.output_dir / "coverhunter_retrieval.png")
    logger.info("metrics: {}", metrics)


if __name__ == "__main__":
    main()
