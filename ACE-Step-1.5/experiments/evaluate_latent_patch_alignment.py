"""Evaluate local VAE-map alignment on matched and mismatched Covers80 pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from loguru import logger

from experiments.plot_latent_patch_alignment import (
    _alignment,
    _load_latent,
    _patches,
    _standardize,
)


def parse_args() -> argparse.Namespace:
    """Read cache index, patch settings, and report path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-frames", type=int, default=31)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--smooth", type=int, default=5)
    return parser.parse_args()


def _auc(positive: list[float], negative: list[float]) -> float:
    """Return pairwise probability that a matched score exceeds a mismatch."""
    comparisons = [
        float(first > second) + 0.5 * float(first == second)
        for first in positive for second in negative
    ]
    return float(np.mean(comparisons))


def _summary(matched: list[float], mismatched: list[float]) -> dict[str, float]:
    """Summarize matched and cyclic-mismatch score distributions."""
    return {
        "matched_mean": float(np.mean(matched)),
        "matched_std": float(np.std(matched)),
        "mismatched_mean": float(np.mean(mismatched)),
        "mismatched_std": float(np.std(mismatched)),
        "mean_gap": float(np.mean(matched) - np.mean(mismatched)),
        "paired_win_rate": float(np.mean(np.asarray(matched) > np.asarray(mismatched))),
        "distribution_auc": _auc(matched, mismatched),
    }


def _score(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Return same-time and best monotonic local-patch similarity scores."""
    similarity = first @ second.T
    _, path_score = _alignment(similarity)
    return float(np.diag(similarity).mean()), path_score


def main() -> None:
    """Compare every true pair with a deterministic wrong-song pairing."""
    args = parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    songs = [str(record["song"]) for record in records]
    sources, targets = [], []
    for index, song in enumerate(songs):
        source = _standardize(_load_latent(records, song, "source"), args.smooth)
        target = _standardize(_load_latent(records, song, "target"), args.smooth)
        sources.append(_patches(source, args.patch_frames, args.stride)[0])
        targets.append(_patches(target, args.patch_frames, args.stride)[0])
        logger.info("prepared {}/{}: {}", index + 1, len(songs), song)
    matched_diagonal, mismatch_diagonal = [], []
    matched_path, mismatch_path = [], []
    rows = []
    for index, song in enumerate(songs):
        wrong_index = (index + 1) % len(songs)
        diagonal, path = _score(sources[index], targets[index])
        wrong_diagonal, wrong_path = _score(sources[index], targets[wrong_index])
        matched_diagonal.append(diagonal)
        mismatch_diagonal.append(wrong_diagonal)
        matched_path.append(path)
        mismatch_path.append(wrong_path)
        rows.append({
            "song": song, "wrong_song": songs[wrong_index],
            "matched_diagonal": diagonal, "mismatched_diagonal": wrong_diagonal,
            "matched_path": path, "mismatched_path": wrong_path,
        })
        logger.info("scored {}/{}: {}", index + 1, len(songs), song)
    report = {
        "pair_count": len(songs), "negative": "next song in index (cyclic)",
        "patch_frames": args.patch_frames, "stride": args.stride,
        "same_time_diagonal": _summary(matched_diagonal, mismatch_diagonal),
        "monotonic_path": _summary(matched_path, mismatch_path),
        "pairs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("wrote {}", args.output)


if __name__ == "__main__":
    main()
