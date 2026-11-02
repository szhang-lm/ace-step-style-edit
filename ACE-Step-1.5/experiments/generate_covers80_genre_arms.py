"""Held-out Covers80 edits with an explicit target genre in the text prompt.

The genre text decides the style direction and is identical for every arm; arms differ
only in how source information is injected (none / uniform / learned structure controller,
same budget). Outputs feed ``score_covers80_genre_arms.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from loguru import logger

from experiments.dynamic_controller_rollout import dynamic_rollout
from experiments.generate_covers80_controller_arms import _decode_arm, _load_controller
from experiments.paired_allocator_setup import initialize_handler, prepare_pair_inputs
from experiments.train_covers80_dynamic_controller import _ConstantController
from experiments.train_covers80_structure_controller import latent_ssm


GENRE_CAPTIONS = {
    "jazz": "jazz cover, swing feel, piano, upright bass, brushed drums, warm vocals",
    "rock": "hard rock cover, distorted electric guitars, heavy drums, powerful vocals",
}


def parse_args() -> argparse.Namespace:
    """Read corpus files, controller checkpoint, and output location."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--structure-controller", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", default="test,validation")
    parser.add_argument("--genres", default="jazz,rock")
    parser.add_argument("--songs", default="", help="optional comma-separated subset")
    parser.add_argument("--total-budget", type=float, default=2.1)
    parser.add_argument("--seed", type=int, default=20261018)
    return parser.parse_args()


def main() -> None:
    """Encode each song with each genre prompt, roll out every arm, and decode."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = set(args.splits.split(","))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] in splits]
    if args.songs:
        records = [r for r in records if r["song"] in args.songs.split(",")]
    transcripts = {p["song"]: p["transcript_a"] for p in
                   json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    handler = initialize_handler()
    decoder = handler.model.decoder.eval()
    decoder.requires_grad_(False)
    device = next(decoder.parameters()).device
    arms = {
        "none": _ConstantController(0.0),
        "uniform": _ConstantController(args.total_budget / 7.0),
        "structure_controller": _load_controller(args.structure_controller, device),
    }
    results = []
    for index, record in enumerate(records):
        for genre in args.genres.split(","):
            pair = prepare_pair_inputs(
                handler, source=Path(record["source_audio"]),
                target=Path(record["target_audio"]),
                lyrics=transcripts[record["song"]], caption=GENRE_CAPTIONS[genre])
            generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
            noise = torch.randn(pair["source"].shape, generator=generator).to(pair["source"])
            src_ssm = latent_ssm(pair["source"], 5)
            tgt_ssm = latent_ssm(pair["target"], 5)
            entry = {"song": record["song"], "split": record["split"], "genre": genre,
                     "arms": {}}
            for name, controller in arms.items():
                with torch.no_grad():
                    output, gates = dynamic_rollout(decoder, controller, pair, 0, noise)
                entry["arms"][name] = _decode_arm(handler, output, gates, record,
                                                  f"{genre}/{name}", src_ssm, tgt_ssm, args)
            results.append(entry)
            logger.info("[{}/{}] {} {} gates={}", index + 1, len(records), record["song"],
                        genre, {k: round(v["gate_sum"], 2) for k, v in entry["arms"].items()})
            del pair
        (args.output_dir / "generation.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
