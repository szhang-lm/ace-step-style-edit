"""Build aligned clips and song-level splits from all official Covers80 pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from experiments.prepare_cover_pair import (
    best_alignment,
    export_clip,
    load_chroma,
)


def parse_args() -> argparse.Namespace:
    """Read corpus preparation paths and clip settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--covers-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--analysis-sr", type=int, default=16000)
    parser.add_argument("--output-sr", type=int, default=48000)
    return parser.parse_args()


def _resolve_audio(root: Path, stem: str) -> Path:
    """Resolve one extension-free path from the official pair lists."""
    matches = list(root.glob(f"{stem}.*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one audio file for {stem}, found {matches}")
    return matches[0]


def _artist(path: Path) -> str:
    """Extract a readable performer name from a Covers80 filename."""
    return path.stem.split("+", 1)[0].replace("_", " ")


def _split(index: int) -> str:
    """Assign deterministic 64/8/8 song-level train/validation/test splits."""
    if index < 64:
        return "train"
    if index < 72:
        return "validation"
    return "test"


def _mapped_span(
    first_chroma: np.ndarray,
    second_chroma: np.ndarray,
    shift: int,
    first_start: int,
    frames: int,
) -> tuple[int, int]:
    """Map an exact source window onto the target through the full DTW path."""
    shifted = np.roll(first_chroma, shift, axis=0)
    _, path = librosa.sequence.dtw(
        X=shifted, Y=second_chroma, metric="cosine", subseq=False,
        backtrack=True, global_constraints=True, band_rad=0.4,
    )
    path = path[::-1]
    selected = (path[:, 0] >= first_start) & (path[:, 0] < first_start + frames)
    mapped = path[selected, 1]
    return int(mapped.min()), int(mapped.max() + 1)


def _export_warped(
    path: Path,
    start_seconds: float,
    end_seconds: float,
    duration: float,
    output: Path,
    sample_rate: int,
) -> float:
    """Time-align a target span to the source duration while preserving pitch."""
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    start = max(0, round(start_seconds * sample_rate))
    stop = min(len(audio), round(end_seconds * sample_rate))
    clip = audio[start:stop]
    wanted = round(duration * sample_rate)
    rate = len(clip) / wanted
    warped = librosa.effects.time_stretch(clip, rate=rate)
    warped = np.pad(warped[:wanted], (0, max(0, wanted - len(warped))))
    sf.write(output, np.stack([warped, warped], axis=1), sample_rate, subtype="PCM_16")
    return rate


def _align_pair(
    first: Path,
    second: Path,
    output: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Align and export one official pair as equal-duration PCM clips."""
    hop = 4096
    _, first_chroma = load_chroma(first, args.analysis_sr, hop)
    _, second_chroma = load_chroma(second, args.analysis_sr, hop)
    frames = max(8, round(args.duration * args.analysis_sr / hop))
    score, shift, first_start, second_center = best_alignment(
        first_chroma, second_chroma, frames
    )
    second_start, second_stop = _mapped_span(
        first_chroma, second_chroma, shift, first_start, frames
    )
    first_center = (first_start + frames / 2) * hop / args.analysis_sr
    output.mkdir(parents=True, exist_ok=True)
    first_clip = output / "version_a.wav"
    second_clip = output / "version_b.wav"
    first_seconds = export_clip(
        first, first_center, args.duration, first_clip, args.output_sr
    )
    second_seconds = second_start * hop / args.analysis_sr
    second_end_seconds = second_stop * hop / args.analysis_sr
    warp_rate = _export_warped(
        second, second_seconds, second_end_seconds, args.duration,
        second_clip, args.output_sr,
    )
    return {
        "song": first.parent.name,
        "version_a": str(first_clip),
        "version_b": str(second_clip),
        "artist_a": _artist(first),
        "artist_b": _artist(second),
        "source_a": str(first),
        "source_b": str(second),
        "start_a": first_seconds,
        "start_b": second_seconds,
        "original_duration_b": second_end_seconds - second_seconds,
        "warp_rate_b": warp_rate,
        "pitch_shift": shift,
        "chroma_distance": score,
    }


def main() -> None:
    """Prepare every pair and write one reusable corpus manifest."""
    args = parse_args()
    first = (args.covers_root / "list1.list").read_text().splitlines()
    second = (args.covers_root / "list2.list").read_text().splitlines()
    if len(first) != 80 or len(second) != 80:
        raise ValueError("official Covers80 lists must each contain 80 entries")
    records = []
    for index, (first_stem, second_stem) in enumerate(zip(first, second)):
        first_path = _resolve_audio(args.covers_root, first_stem)
        second_path = _resolve_audio(args.covers_root, second_stem)
        record = _align_pair(
            first_path,
            second_path,
            args.output_dir / Path(first_stem).parent,
            args,
        )
        record["split"] = _split(index)
        records.append(record)
        print(f"[{index + 1:02d}/80] {record['song']} {record['chroma_distance']:.4f}")
    manifest = {"duration_seconds": args.duration, "pairs": records}
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
