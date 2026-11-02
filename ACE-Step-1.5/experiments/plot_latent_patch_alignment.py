"""Align source and cover VAE feature maps through local 2-D latent patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    """Read cached-pair names and output destinations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--song", required=True)
    parser.add_argument("--negative-song", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-frames", type=int, default=31)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--smooth", type=int, default=5)
    return parser.parse_args()


def _load_latent(records: list[dict[str, object]], song: str, key: str) -> np.ndarray:
    """Load one time-by-channel latent array from the pair cache."""
    matches = [record for record in records if record["song"] == song]
    if len(matches) != 1:
        raise ValueError(f"Expected one pair for {song}, found {len(matches)}")
    pair = torch.load(str(matches[0]["cache"]), map_location="cpu", weights_only=True)
    return pair[key][0].float().numpy()


def _standardize(latent: np.ndarray, smooth: int) -> np.ndarray:
    """Smooth in time and normalize each learned latent channel."""
    tensor = torch.from_numpy(latent).T.unsqueeze(0)
    tensor = torch.nn.functional.avg_pool1d(tensor, smooth, 1, smooth // 2)
    result = tensor[0].T[: len(latent)].numpy()
    return (result - result.mean(0)) / np.maximum(result.std(0), 1e-5)


def _patches(latent: np.ndarray, width: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Flatten overlapping channel-by-time image patches into descriptors."""
    if width % 2 == 0:
        raise ValueError("patch-frames must be odd")
    padded = np.pad(latent, ((width // 2, width // 2), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)
    centers = np.arange(0, len(latent), stride)
    descriptors = windows[centers].reshape(len(centers), -1)
    descriptors /= np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-8)
    return descriptors, centers


def _alignment(similarity: np.ndarray, gap: float = 0.03) -> tuple[np.ndarray, float]:
    """Find a global monotonic high-similarity path with a small warp penalty."""
    rows, columns = similarity.shape
    score = np.full((rows, columns), -np.inf, dtype=np.float32)
    parent = np.zeros((rows, columns), dtype=np.int8)
    score[0, 0] = similarity[0, 0]
    for row in range(rows):
        for column in range(columns):
            if row == 0 and column == 0:
                continue
            candidates = (
                score[row - 1, column - 1] if row and column else -np.inf,
                score[row - 1, column] - gap if row else -np.inf,
                score[row, column - 1] - gap if column else -np.inf,
            )
            move = int(np.argmax(candidates))
            score[row, column] = similarity[row, column] + candidates[move]
            parent[row, column] = move
    row, column = rows - 1, columns - 1
    path = [(row, column)]
    while row or column:
        move = parent[row, column]
        if move == 0:
            row, column = row - 1, column - 1
        elif move == 1:
            row -= 1
        else:
            column -= 1
        path.append((row, column))
    path_array = np.asarray(path[::-1])
    mean_similarity = float(similarity[path_array[:, 0], path_array[:, 1]].mean())
    return path_array, mean_similarity


def _draw_latent(axis: plt.Axes, latent: np.ndarray, title: str, limit: float) -> None:
    """Draw one standardized channel-by-time latent feature map."""
    axis.imshow(latent.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-limit,
                vmax=limit, extent=(0, 20, 0, latent.shape[1]))
    axis.set_title(title)
    axis.set_xlabel("time (seconds)")
    axis.set_ylabel("latent channel")


def _draw_match(
    axis: plt.Axes, similarity: np.ndarray, path: np.ndarray, title: str
) -> None:
    """Draw cross-song patch similarity and its best monotonic path."""
    axis.imshow(similarity, origin="lower", aspect="auto", cmap="magma", vmin=-0.3, vmax=0.7,
                extent=(0, 20, 0, 20))
    x = path[:, 1] / max(similarity.shape[1] - 1, 1) * 20
    y = path[:, 0] / max(similarity.shape[0] - 1, 1) * 20
    axis.plot(x, y, color="cyan", linewidth=1.6)
    axis.set_title(title)
    axis.set_xlabel("candidate time (seconds)")
    axis.set_ylabel("source time (seconds)")


def main() -> None:
    """Plot direct local-map alignment for a cover and an unrelated recording."""
    args = parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    raw = [
        _load_latent(records, args.song, "source"),
        _load_latent(records, args.song, "target"),
        _load_latent(records, args.negative_song, "target"),
    ]
    latents = [_standardize(latent, args.smooth) for latent in raw]
    patch_data = [_patches(latent, args.patch_frames, args.stride) for latent in latents]
    matched = patch_data[0][0] @ patch_data[1][0].T
    unrelated = patch_data[0][0] @ patch_data[2][0].T
    matched_path, matched_score = _alignment(matched)
    unrelated_path, unrelated_score = _alignment(unrelated)
    diagonal_matched = float(np.diag(matched).mean())
    diagonal_unrelated = float(np.diag(unrelated).mean())

    figure, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    limit = float(np.percentile(np.abs(np.concatenate(latents)), 99))
    titles = [f"{args.song}: source", f"{args.song}: real cover",
              f"{args.negative_song}: unrelated"]
    for axis, latent, title in zip(axes[0], latents, titles):
        _draw_latent(axis, latent, title, limit)
    _draw_match(axes[1, 0], matched, matched_path,
                f"source ↔ real cover\npath score={matched_score:.3f}")
    _draw_match(axes[1, 1], unrelated, unrelated_path,
                f"source ↔ unrelated\npath score={unrelated_score:.3f}")
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.02, 0.95,
        f"Local patch: {args.patch_frames} frames × 64 channels\n"
        f"Stride: {args.stride} frames\n\n"
        f"Best-path score\n  real cover: {matched_score:.4f}\n"
        f"  unrelated:  {unrelated_score:.4f}\n"
        f"  gap:        {matched_score - unrelated_score:+.4f}\n\n"
        f"Same-time diagonal\n  real cover: {diagonal_matched:.4f}\n"
        f"  unrelated:  {diagonal_unrelated:.4f}",
        va="top", fontsize=13, family="monospace",
    )
    figure.suptitle("Cross-song matching of local VAE latent patterns", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    metrics = {
        "song": args.song, "negative_song": args.negative_song,
        "patch_frames": args.patch_frames, "stride": args.stride,
        "matched_path_score": matched_score, "unrelated_path_score": unrelated_score,
        "path_score_gap": matched_score - unrelated_score,
        "matched_diagonal_score": diagonal_matched,
        "unrelated_diagonal_score": diagonal_unrelated,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plt.close(figure)


if __name__ == "__main__":
    main()
