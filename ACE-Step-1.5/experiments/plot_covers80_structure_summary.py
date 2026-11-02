"""Plot corpus-level retrieval evidence from VAE latent self-similarity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    """Read the Covers80 cache index and output locations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    return parser.parse_args()


def _structure_vector(latent: torch.Tensor) -> torch.Tensor:
    """Convert a latent sequence into a normalized macro self-similarity vector."""
    latent = torch.nn.functional.avg_pool1d(latent.float().transpose(1, 2), 21, 5, 10)[0].T
    latent = (latent - latent.mean(0)) / latent.std(0).clamp_min(1e-5)
    latent = torch.nn.functional.normalize(latent, dim=1)
    structure = (latent @ latent.T).flatten()
    return (structure - structure.mean()) / structure.std().clamp_min(1e-5)


def _load_matrix(records: list[dict[str, object]]) -> torch.Tensor:
    """Compute every source-to-cover self-structure correlation."""
    sources, targets = [], []
    for record in records:
        pair = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        sources.append(_structure_vector(pair["source"]))
        targets.append(_structure_vector(pair["target"]))
    source_matrix = torch.stack(sources)
    target_matrix = torch.stack(targets)
    return source_matrix @ target_matrix.T / source_matrix.shape[1]


def _metrics(matrix: torch.Tensor) -> dict[str, object]:
    """Summarize matched-vs-mismatched structure similarity and retrieval rank."""
    count = matrix.shape[0]
    matched = matrix.diag()
    mask = ~torch.eye(count, dtype=torch.bool)
    mismatched = matrix[mask]
    ranks = [1 + int((matrix[index] > matrix[index, index]).sum()) for index in range(count)]
    return {
        "matched_mean": float(matched.mean()),
        "mismatched_mean": float(mismatched.mean()),
        "gap": float(matched.mean() - mismatched.mean()),
        "mean_rank": sum(ranks) / count,
        "median_rank": float(np.median(ranks)),
        "top_1": sum(rank == 1 for rank in ranks),
        "top_10": sum(rank <= 10 for rank in ranks),
        "ranks": ranks,
    }


def main() -> None:
    """Render similarity matrix, distributions, and retrieval-rank evidence."""
    args = parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    matrix = _load_matrix(records)
    metrics = _metrics(matrix)
    matched = matrix.diag().numpy()
    mismatched = matrix[~torch.eye(len(records), dtype=torch.bool)].numpy()
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    low, high = np.percentile(matrix.numpy(), [5, 95])
    image = axes[0].imshow(matrix.numpy(), cmap="viridis", vmin=low, vmax=high)
    axes[0].plot(np.arange(len(records)), np.arange(len(records)), color="red", linewidth=0.7)
    axes[0].set_title("VAE latent macro-structure retrieval")
    axes[0].set_xlabel("candidate cover index")
    axes[0].set_ylabel("source song index")
    plt.colorbar(image, ax=axes[0], fraction=0.046, pad=0.03)
    axes[1].hist(mismatched, bins=45, alpha=0.65, density=True, label="mismatched")
    axes[1].hist(matched, bins=18, alpha=0.75, density=True, label="matched")
    axes[1].axvline(metrics["matched_mean"], color="tab:orange", linestyle="--")
    axes[1].axvline(metrics["mismatched_mean"], color="tab:blue", linestyle="--")
    axes[1].set_title("Structure-correlation distributions")
    axes[1].set_xlabel("self-similarity-matrix correlation")
    axes[1].legend()
    axes[2].hist(metrics["ranks"], bins=np.arange(1, 82, 5), color="tab:green")
    axes[2].axvline(40.5, color="black", linestyle="--", label="random mean rank")
    axes[2].set_title("Rank of the correct cover among 80")
    axes[2].set_xlabel("retrieval rank (lower is better)")
    axes[2].legend()
    figure.suptitle(
        f"Matched {metrics['matched_mean']:.3f} vs mismatched {metrics['mismatched_mean']:.3f}; "
        f"Top-1 {metrics['top_1']}/80, Top-10 {metrics['top_10']}/80",
        fontsize=14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
