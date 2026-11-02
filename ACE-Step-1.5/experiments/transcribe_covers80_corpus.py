"""Transcribe all aligned Covers80 clips and attach automatic quality signals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from qwen_asr import Qwen3ASRModel


def parse_args() -> argparse.Namespace:
    """Read input manifest, local ASR model, and output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def _tokens(text: str) -> list[str]:
    """Normalize an English transcript for conservative overlap scoring."""
    return re.findall(r"[a-z']+", text.lower())


def _transcribe_batch(model: Qwen3ASRModel, audio: list[str]) -> list[str]:
    """Return plain texts from one batched Qwen3-ASR call."""
    results = model.transcribe(
        audio=audio,
        language="English",
        return_time_stamps=False,
    )
    return [item.text.strip() for item in results]


def main() -> None:
    """Transcribe every version once and write an enriched manifest."""
    args = parse_args()
    manifest_path = args.output if args.output.exists() else args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = Qwen3ASRModel.from_pretrained(
        str(args.model), device_map=args.device, dtype="float32"
    )
    pairs = manifest["pairs"]
    pending = []
    for index, pair in enumerate(pairs):
        if "transcript_a" in pair:
            tokens_a = _tokens(pair["transcript_a"])
            alignment = max(
                0.0, min(1.0, (0.10 - pair["chroma_distance"]) / 0.08)
            )
            pair["words_a"] = len(tokens_a)
            pair["quality_weight"] = min(1.0, len(tokens_a) / 12.0) * alignment
            print(f"[{index + 1:02d}/{len(pairs)}] {pair['song']} cached", flush=True)
            continue
        pending.append((index, pair))
    for offset in range(0, len(pending), 8):
        batch = pending[offset:offset + 8]
        texts = _transcribe_batch(model, [str(pair["version_a"]) for _, pair in batch])
        for (index, pair), text_a in zip(batch, texts):
            tokens_a = _tokens(text_a)
            alignment = max(0.0, min(1.0, (0.10 - pair["chroma_distance"]) / 0.08))
            pair.update(transcript_a=text_a, words_a=len(tokens_a),
                        quality_weight=min(1.0, len(tokens_a) / 12.0) * alignment)
            print(f"[{index + 1:02d}/{len(pairs)}] {pair['song']} "
                  f"words={len(tokens_a)} quality={pair['quality_weight']:.2f}", flush=True)
        args.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
