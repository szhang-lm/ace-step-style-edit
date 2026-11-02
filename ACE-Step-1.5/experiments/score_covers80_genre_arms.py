"""Score genre-prompted arms: did the style move to the prompted genre, and was content kept?

* Style: CLAP text score for the prompted genre, minus the same score of the original
  clip (``genre_gain``; > 0 means the edit moved toward the prompted genre).
* Melody: pitch-invariant CENS-chroma DTW similarity to the original (higher = kept).
* Lyrics: Qwen3-ASR word coverage of the original transcript.

Run ``--metric clap``, ``--metric asr``, then ``--metric summary`` (one model per process).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from score_covers80_style_lyrics import _coverage, _tokens
from summarize_oracle_multisong import chroma_distance


GENRE_PROMPTS = {
    "jazz": "smooth vocal jazz with piano, upright bass and brushed drums",
    "rock": "hard rock with distorted electric guitars, heavy drums and powerful vocals",
}


def parse_args() -> argparse.Namespace:
    """Read manifest, generation file, and which metric to compute."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--metric", choices=("clap", "asr", "summary"), required=True)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--asr-device", default="mps")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def run_clap(args, pairs, entries) -> None:
    """Genre text scores and chroma similarity for the original and every arm."""
    import torch
    from evaluate_nonuniform_noise import ClapEmbedder, load_audio, to_mono_48k

    clap = ClapEmbedder()
    texts = {}
    for genre, prompt in GENRE_PROMPTS.items():
        inputs = clap.processor(text=[prompt], return_tensors="pt")
        inputs = {k: v.to(clap.device) for k, v in inputs.items()}
        with torch.no_grad():
            feature = clap.model.get_text_features(**inputs).squeeze(0).float().cpu().numpy()
        texts[genre] = feature / (np.linalg.norm(feature) + 1e-12)

    def genre_score(path: Path, genre: str) -> float:
        feature = clap.embed(to_mono_48k(*load_audio(path)))
        return float(feature @ texts[genre] / (np.linalg.norm(feature) + 1e-12))

    rows = []
    for entry in entries:
        original = args.audio_root / pairs[entry["song"]]["version_a"]
        base = genre_score(original, entry["genre"])
        row = {"song": entry["song"], "genre": entry["genre"], "original_score": base}
        for name, arm in entry["arms"].items():
            wav = args.audio_root / arm["wav"]
            score = genre_score(wav, entry["genre"])
            row[name] = {"genre_score": score, "genre_gain": score - base,
                         "chroma_similarity": 1.0 - chroma_distance(original, wav)}
        rows.append(row)
        print(entry["song"], entry["genre"],
              {k: round(v["genre_gain"], 3) for k, v in row.items() if isinstance(v, dict)},
              flush=True)
    (args.output_dir / "clap_chroma_scores.json").write_text(json.dumps(rows, indent=2))


def run_asr(args, pairs, entries) -> None:
    """Transcribe every arm and score coverage of the original transcript."""
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(str(args.asr_model), device_map=args.asr_device,
                                          dtype="float32")
    original_check = model.transcribe(
        audio=[str(args.audio_root / pairs[entries[0]["song"]]["version_a"])],
        language="English", return_time_stamps=False)[0].text
    print("sanity (original clip):", original_check, flush=True)
    rows = []
    for entry in entries:
        reference = _tokens(pairs[entry["song"]]["transcript_a"])
        names = list(entry["arms"])
        results = model.transcribe(
            audio=[str(args.audio_root / entry["arms"][n]["wav"]) for n in names],
            language="English", return_time_stamps=False)
        row = {"song": entry["song"], "genre": entry["genre"],
               "reference_words": len(reference)}
        for name, item in zip(names, results):
            row[name] = {"text": item.text.strip(),
                         "coverage": _coverage(reference, _tokens(item.text))}
        rows.append(row)
        print(entry["song"], entry["genre"], len(reference),
              {n: round(row[n]["coverage"], 2) for n in names}, flush=True)
    (args.output_dir / "asr_scores.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2))


def run_summary(args) -> None:
    """Per-arm means and per-song wins of the learned controller over uniform."""
    clap = json.loads((args.output_dir / "clap_chroma_scores.json").read_text())
    asr_path = args.output_dir / "asr_scores.json"
    asr = json.loads(asr_path.read_text()) if asr_path.exists() else []
    asr = [r for r in asr if r["reference_words"] >= 8]
    arms = [k for k, v in clap[0].items() if isinstance(v, dict)]
    summary = {}
    for arm in arms:
        summary[arm] = {
            "genre_gain": float(np.mean([r[arm]["genre_gain"] for r in clap])),
            "chroma_similarity": float(np.mean([r[arm]["chroma_similarity"] for r in clap])),
        }
        if asr:
            summary[arm]["lyric_coverage"] = float(np.mean([r[arm]["coverage"] for r in asr]))
    wins = {
        "genre_gain": sum(r["structure_controller"]["genre_gain"]
                          >= r["uniform"]["genre_gain"] for r in clap),
        "chroma_similarity": sum(r["structure_controller"]["chroma_similarity"]
                                 > r["uniform"]["chroma_similarity"] for r in clap),
    }
    if asr:
        wins["lyric_coverage"] = sum(r["structure_controller"]["coverage"]
                                     > r["uniform"]["coverage"] for r in asr)
    report = {"edits": len(clap), "lyric_edits": len(asr), "summary": summary,
              "structure_vs_uniform_wins": wins}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    """Dispatch to the requested metric."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = {p["song"]: p for p in
             json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    entries = json.loads(args.generation.read_text(encoding="utf-8"))
    if args.metric == "clap":
        run_clap(args, pairs, entries)
    elif args.metric == "asr":
        run_asr(args, pairs, entries)
    else:
        run_summary(args)


if __name__ == "__main__":
    main()
