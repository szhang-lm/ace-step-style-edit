"""Visualize macro structural similarity between a song and its real cover."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch


def parse_args() -> argparse.Namespace:
    """Read cache index, matched song, negative song, and output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--song", required=True)
    parser.add_argument("--negative-song", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smooth", type=int, default=21)
    return parser.parse_args()


def _record(records: list[dict[str, object]], song: str) -> dict[str, object]:
    """Resolve exactly one song record from the cache index."""
    matches = [record for record in records if record["song"] == song]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {song}, found {len(matches)}")
    return matches[0]


def _latent(record: dict[str, object], key: str, width: int) -> np.ndarray:
    """Load, temporally smooth, and standardize one cached VAE latent."""
    pair = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
    latent = pair[key][0].float().transpose(0, 1).unsqueeze(0)
    latent = torch.nn.functional.avg_pool1d(latent, width, 1, width // 2)[0].transpose(0, 1)
    latent = (latent - latent.mean(0)) / latent.std(0).clamp_min(1e-5)
    return latent[::5].numpy()


def _chroma(path: str, frames: int) -> np.ndarray:
    """Extract CENS chroma and resize it to the latent timeline."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    chroma = librosa.feature.chroma_cens(y=mono, sr=rate, hop_length=2048)
    return librosa.util.fix_length(
        librosa.resample(chroma, orig_sr=chroma.shape[1], target_sr=frames), size=frames, axis=1
    ).T


def _similarity(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Build a frame-to-frame cosine similarity matrix."""
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-8)
    return first @ second.T


def _structure_score(first: np.ndarray, second: np.ndarray) -> float:
    """Correlate aligned self-similarity matrices as a macro-structure score."""
    one = _similarity(first, first).reshape(-1)
    two = _similarity(second, second).reshape(-1)
    return float(np.corrcoef(one, two)[0, 1])


def _draw_matrix(axis: plt.Axes, matrix: np.ndarray, title: str) -> None:
    """Draw a square similarity heatmap with source and target time axes."""
    image = axis.imshow(matrix, origin="lower", aspect="auto", cmap="magma", vmin=-1, vmax=1)
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("cover time")
    axis.set_ylabel("source time")
    plt.colorbar(image, ax=axis, fraction=0.046, pad=0.03)


def main() -> None:
    """Create latent-channel and structural similarity diagnostic panels."""
    args = parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    matched = _record(records, args.song)
    negative = _record(records, args.negative_song)
    source = _latent(matched, "source", args.smooth)
    cover = _latent(matched, "target", args.smooth)
    unrelated = _latent(negative, "target", args.smooth)
    source_chroma = _chroma(str(matched["source_audio"]), len(source))
    cover_chroma = _chroma(str(matched["target_audio"]), len(source))
    negative_chroma = _chroma(str(negative["target_audio"]), len(source))
    figure, axes = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    vmax = np.percentile(np.abs(np.concatenate([source, cover])), 99)
    for axis, data, title in zip(
        axes[0], [source.T, cover.T, unrelated.T],
        ["source VAE latent", "matched-cover VAE latent", "unrelated-cover VAE latent"],
    ):
        image = axis.imshow(data, origin="lower", aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axis.set_title(title)
        axis.set_xlabel("time frame")
        axis.set_ylabel("latent channel")
        plt.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    latent_match = _similarity(source, cover)
    latent_negative = _similarity(source, unrelated)
    _draw_matrix(axes[1, 0], latent_match, "latent cross-similarity: matched")
    _draw_matrix(axes[1, 1], latent_negative, "latent cross-similarity: unrelated")
    latent_delta = _similarity(source, source) - _similarity(cover, cover)
    image = axes[1, 2].imshow(latent_delta, origin="lower", aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    axes[1, 2].set_title(f"latent self-structure difference\nSSM corr={_structure_score(source, cover):.3f}")
    plt.colorbar(image, ax=axes[1, 2], fraction=0.046, pad=0.03)
    _draw_matrix(axes[2, 0], _similarity(source_chroma, cover_chroma), "CENS-chroma: matched")
    _draw_matrix(axes[2, 1], _similarity(source_chroma, negative_chroma), "CENS-chroma: unrelated")
    axes[2, 2].axis("off")
    axes[2, 2].text(0, 0.85, f"Song: {args.song}\nNegative: {args.negative_song}\n\n"
                         f"Latent SSM corr (matched): {_structure_score(source, cover):.3f}\n"
                         f"Latent SSM corr (negative): {_structure_score(source, unrelated):.3f}\n"
                         f"Chroma SSM corr (matched): {_structure_score(source_chroma, cover_chroma):.3f}\n"
                         f"Chroma SSM corr (negative): {_structure_score(source_chroma, negative_chroma):.3f}",
                         va="top", fontsize=13, family="monospace")
    figure.suptitle("Real-cover macro similarity: VAE latent vs music-aware features", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
