"""Plot source and real-cover VAE latents with directly comparable scales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    """Read the cached pair index, song name, and image destination."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--song", required=True)
    parser.add_argument("--negative-song", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load_pair(index: Path, song: str) -> tuple[np.ndarray, np.ndarray]:
    """Load source and target latents for exactly one cached song pair."""
    records = json.loads(index.read_text(encoding="utf-8"))
    matches = [record for record in records if record["song"] == song]
    if len(matches) != 1:
        raise ValueError(f"Expected one pair for {song}, found {len(matches)}")
    pair = torch.load(str(matches[0]["cache"]), map_location="cpu", weights_only=True)
    return pair["source"][0].float().numpy(), pair["target"][0].float().numpy()


def _joint_normalize(*latents: np.ndarray) -> list[np.ndarray]:
    """Normalize each channel using statistics shared by every displayed song."""
    combined = np.concatenate(latents, axis=0)
    mean = combined.mean(axis=0, keepdims=True)
    scale = combined.std(axis=0, keepdims=True).clip(1e-5)
    return [(latent - mean) / scale for latent in latents]


def _smooth(latent: np.ndarray, width: int = 21) -> np.ndarray:
    """Apply a centered moving average over time without mixing channels."""
    tensor = torch.from_numpy(latent).T.unsqueeze(0)
    result = torch.nn.functional.avg_pool1d(tensor, width, 1, width // 2)
    return result[0].T[:latent.shape[0]].numpy()


def _panel(
    axis: plt.Axes, latent: np.ndarray, title: str, limit: float
) -> plt.AxesImage:
    """Draw one channel-by-time latent heatmap on a fixed 20-second axis."""
    image = axis.imshow(
        latent.T, origin="lower", aspect="auto", cmap="RdBu_r",
        vmin=-limit, vmax=limit, extent=(0, 20, 0, latent.shape[1]),
    )
    axis.set_title(title)
    axis.set_xlabel("time (seconds)")
    axis.set_ylabel("VAE latent channel")
    return image


def main() -> None:
    """Save comparable views of a source, its cover, and an unrelated song."""
    args = parse_args()
    source, cover = _load_pair(args.index, args.song)
    _, unrelated = _load_pair(args.index, args.negative_song)
    normalized = _joint_normalize(source, cover, unrelated)
    smoothed = [_smooth(latent) for latent in normalized]
    raw = [source, cover, unrelated]
    raw_limit = float(np.percentile(np.abs(np.concatenate(raw)), 99))
    smooth_limit = float(
        np.percentile(np.abs(np.concatenate(smoothed)), 99)
    )
    figure, axes = plt.subplots(6, 1, figsize=(16, 17), constrained_layout=True)
    raw_titles = [f"{args.song}: original", f"{args.song}: real cover",
                  f"{args.negative_song}: unrelated cover"]
    smooth_titles = [f"{title} — jointly normalized + smoothed" for title in raw_titles]
    raw_image = None
    smooth_image = None
    for axis, latent, title in zip(axes[:3], raw, raw_titles):
        raw_image = _panel(axis, latent, title, raw_limit)
    for axis, latent, title in zip(axes[3:], smoothed, smooth_titles):
        smooth_image = _panel(axis, latent, title, smooth_limit)
    figure.colorbar(raw_image, ax=axes[:3], pad=0.01, label="raw latent value")
    figure.colorbar(smooth_image, ax=axes[3:], pad=0.01, label="normalized latent value")
    figure.suptitle("Direct VAE feature comparison", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=190)
    plt.close(figure)


if __name__ == "__main__":
    main()
