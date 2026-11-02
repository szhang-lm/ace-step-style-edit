"""Cache ACE conditioning tensors for every official Covers80 pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.paired_allocator_setup import initialize_handler, prepare_pair_inputs


def parse_args() -> argparse.Namespace:
    """Read enriched manifest and tensor-cache destination."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _caption(artist: str) -> str:
    """Build a target-style instruction without leaking target audio at inference."""
    return (
        f"a cover song in the musical style and arrangement of {artist}, "
        "preserve the lyrics, melody, rhythm, structure, and original singer identity"
    )


def _cpu_pair(pair: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Detach cached tensors from MPS so cache files remain portable."""
    return {name: value.detach().cpu().contiguous() for name, value in pair.items()}


def _cache_direction(
    handler: object,
    record: dict[str, object],
    source_key: str,
    target_key: str,
    transcript_key: str,
    artist_key: str,
    output: Path,
) -> None:
    """Encode and save one ordered source-to-target training example."""
    if output.exists():
        return
    pair = prepare_pair_inputs(
        handler,
        source=Path(str(record[source_key])),
        target=Path(str(record[target_key])),
        lyrics=str(record[transcript_key]),
        caption=_caption(str(record[artist_key])),
    )
    torch.save(_cpu_pair(pair), output)
    del pair
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    """Load ACE once, cache all 80 ordered pairs, and write the training index."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    handler = initialize_handler()
    index = []
    for number, record in enumerate(manifest["pairs"]):
        song_dir = args.output_dir / str(record["song"])
        song_dir.mkdir(parents=True, exist_ok=True)
        directions = (("a_to_b", "version_a", "version_b", "transcript_a", "artist_b"),)
        for name, source, target, transcript, artist in directions:
            output = song_dir / f"{name}.pt"
            _cache_direction(
                handler, record, source, target, transcript, artist, output
            )
            index.append(
                {
                    "song": record["song"],
                    "direction": name,
                    "split": record["split"],
                    "quality_weight": record["quality_weight"],
                    "cache": str(output),
                    "source_audio": record[source],
                    "target_audio": record[target],
                    "caption": _caption(str(record[artist])),
                }
            )
        (args.output_dir / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[{number + 1:02d}/80] cached {record['song']}", flush=True)


if __name__ == "__main__":
    main()
