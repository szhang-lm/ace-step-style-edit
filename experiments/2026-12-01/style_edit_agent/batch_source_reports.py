"""Reuse the audio model once per assigned GPU for the existing song split."""

import argparse
import json
from pathlib import Path

from audio_understanding import AudioUnderstanding
from source_audio import validate_source_report

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=4)
    args = parser.parse_args()
    songs = json.loads((HERE / "data/week1/song_split.json").read_text())["songs"]
    # Test audio stays untouched until the experimental protocol is frozen.
    songs = [song for song in songs if song["split"] != "test"]
    model = None
    for song in songs[args.shard_index::args.shard_count]:
        path = HERE / "data/source_reports" / (song["song_id"] + "_omni_caption.json")
        existing = [path, path.with_name(song["song_id"] + "_omni_caption_cpu.json")]
        cached = next((p for p in existing if p.is_file()), None)
        if cached:
            validate_source_report(json.loads(cached.read_text()), song["source_path"], require_understanding=True)
            print(song["song_id"], "cached", flush=True)
            continue
        if model is None:
            model = AudioUnderstanding(device=args.device)
        try:
            report = model.describe(song["source_path"])
            validate_source_report(report, song["source_path"], require_understanding=True)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(song["song_id"], "completed", flush=True)
        except (ValueError, RuntimeError) as error:
            path.with_suffix(".failed.json").write_text(json.dumps({"error": str(error),
                "raw_response": getattr(model, "last_response", None)}, ensure_ascii=False, indent=2))
            print(song["song_id"], "failed", str(error), flush=True)


if __name__ == "__main__":
    main()
