"""Cache Covers80 conditioning with explicit genre captions (same text as genre evaluation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.cache_covers80_training_pairs import _cpu_pair
from experiments.generate_covers80_genre_arms import GENRE_CAPTIONS
from experiments.paired_allocator_setup import initialize_handler, prepare_pair_inputs


def parse_args() -> argparse.Namespace:
    """Read the existing index/manifest and the genre-cache destination."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--genres", default="jazz,rock")
    parser.add_argument("--splits", default="train,validation")
    return parser.parse_args()


def main() -> None:
    """Encode every song once per genre caption and write a genre-aware index."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = set(args.splits.split(","))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] in splits]
    transcripts = {p["song"]: p["transcript_a"] for p in
                   json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    handler = initialize_handler()
    index = []
    for number, record in enumerate(records):
        for genre in args.genres.split(","):
            output = args.output_dir / record["song"] / f"{genre}.pt"
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                pair = prepare_pair_inputs(
                    handler, source=Path(record["source_audio"]),
                    target=Path(record["target_audio"]),
                    lyrics=transcripts[record["song"]], caption=GENRE_CAPTIONS[genre])
                torch.save(_cpu_pair(pair), output)
                del pair
            index.append({**record, "genre": genre, "cache": str(output),
                          "caption": GENRE_CAPTIONS[genre]})
        print(f"[{number + 1:02d}/{len(records)}] {record['song']}", flush=True)
    (args.output_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
