"""Score controller arms on what the cover task needs: style moved, lyrics kept.

* Style (CLAP audio): ``style_shift = cos(output, real cover) - cos(output, original)``;
  positive means the output sounds more like the real cover than like the original.
* Lyrics (Qwen3-ASR): fraction of the original clip's transcript words recovered.

Run once with ``--metric clap`` and once with ``--metric asr`` (one model per process).
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    """Read manifest, generation files, and which metric to compute."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--generation", type=Path, nargs="+", required=True)
    parser.add_argument("--metric", choices=("clap", "asr", "summary"), required=True)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _merged_arms(paths: list[Path]) -> dict[str, dict[str, str]]:
    """Map song -> arm -> wav across several generation files."""
    songs: dict[str, dict[str, str]] = {}
    for path in paths:
        for entry in json.loads(path.read_text(encoding="utf-8")):
            arms = songs.setdefault(entry["song"], {})
            for name, arm in entry["arms"].items():
                arms[name] = arm["wav"]
    return songs


def _tokens(text: str) -> list[str]:
    """Normalize an English transcript into lowercase word tokens."""
    return re.findall(r"[a-z']+", text.lower())


def _coverage(reference: list[str], hypothesis: list[str]) -> float:
    """Fraction of reference words matched in order by the hypothesis."""
    if not reference:
        return float("nan")
    matcher = difflib.SequenceMatcher(a=reference, b=hypothesis, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks()) / len(reference)


def run_clap(args, pairs, songs) -> None:
    """Embed original, real cover, and every arm with CLAP audio features."""
    from evaluate_nonuniform_noise import ClapEmbedder, load_audio, to_mono_48k

    clap = ClapEmbedder()

    def embed(path: Path) -> np.ndarray:
        feature = clap.embed(to_mono_48k(*load_audio(path)))
        return feature / (np.linalg.norm(feature) + 1e-12)

    rows = {}
    for song, arms in songs.items():
        pair = pairs[song]
        original = embed(args.audio_root / pair["version_a"])
        cover = embed(args.audio_root / pair["version_b"])
        row = {"original_vs_cover": float(original @ cover)}
        for name, wav in arms.items():
            vector = embed(args.audio_root / wav)
            row[name] = {"to_cover": float(vector @ cover),
                         "to_original": float(vector @ original),
                         "style_shift": float(vector @ cover - vector @ original)}
        rows[song] = row
        print(song, {k: round(v["style_shift"], 3) for k, v in row.items()
                     if isinstance(v, dict)}, flush=True)
    (args.output_dir / "clap_scores.json").write_text(json.dumps(rows, indent=2))


def run_asr(args, pairs, songs) -> None:
    """Transcribe every arm and score word coverage against the original transcript."""
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(str(args.asr_model), device_map="cpu",
                                          dtype="float32")
    rows = {}
    for song, arms in songs.items():
        reference = _tokens(pairs[song]["transcript_a"])
        names = list(arms)
        results = model.transcribe(audio=[str(args.audio_root / arms[n]) for n in names], language="English",
                                   return_time_stamps=False)
        row = {"reference_words": len(reference)}
        for name, item in zip(names, results):
            row[name] = {"text": item.text.strip(),
                         "coverage": _coverage(reference, _tokens(item.text))}
        rows[song] = row
        print(song, len(reference), {n: round(row[n]["coverage"], 2) for n in names},
              flush=True)
    (args.output_dir / "asr_scores.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2))


def run_summary(args) -> None:
    """Average both metrics per arm (songs with too few words are skipped for ASR)."""
    clap = json.loads((args.output_dir / "clap_scores.json").read_text())
    asr = json.loads((args.output_dir / "asr_scores.json").read_text())
    arms = [k for k, v in next(iter(clap.values())).items() if isinstance(v, dict)]
    lyric_songs = [s for s, r in asr.items() if r["reference_words"] >= 8]
    summary = {}
    for arm in arms:
        summary[arm] = {
            "style_shift": float(np.mean([clap[s][arm]["style_shift"] for s in clap])),
            "to_cover": float(np.mean([clap[s][arm]["to_cover"] for s in clap])),
            "to_original": float(np.mean([clap[s][arm]["to_original"] for s in clap])),
            "lyric_coverage": float(np.mean([asr[s][arm]["coverage"] for s in lyric_songs])),
        }
    report = {"songs": len(clap), "lyric_songs": len(lyric_songs), "summary": summary}
    (args.output_dir / "style_lyric_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    """Dispatch to the requested metric."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = {p["song"]: p for p in
             json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    songs = _merged_arms(args.generation)
    if args.metric == "clap":
        run_clap(args, pairs, songs)
    elif args.metric == "asr":
        run_asr(args, pairs, songs)
    else:
        run_summary(args)


if __name__ == "__main__":
    main()
