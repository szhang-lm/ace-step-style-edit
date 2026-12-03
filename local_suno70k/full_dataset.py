"""Load every published song and preserve the unmodified metadata and captions."""

import json
from pathlib import Path

from transfer import download

HERE = Path(__file__).resolve().parent
REVISION = "a3899e7add50f5c189d9fc8cd8e96b90160cd30f"


def load_full_dataset(output, manifest):
    """Download verified original annotation files and join all IDs without filtering."""
    verified = json.loads((HERE / "metadata_verified.json").read_text(encoding="utf-8"))
    metadata = output / "metadata"
    for file in verified["files"]:
        download({"rfilename": file["file"], "size": file["size"],
                  "lfs": {"sha256": file["sha256"]}}, REVISION, metadata,
                 model_id="datasets/lsfhuihuiff/suno70k")
    captions = {Path(r["path"]).stem: r.get("Qwen_caption", "")
                for r in json.loads((metadata / "qwen2_caption_postprocess.json").read_text(encoding="utf-8"))}
    raw = {}
    with (metadata / "suno70k_metadata.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in raw:
                raise ValueError("Duplicate song ID in original metadata")
            raw[row["id"]] = row
    with manifest.open(encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    if {r["id"] for r in entries} != set(raw) or len(entries) != len(raw):
        raise ValueError("Full manifest does not match original metadata")
    rows = []
    for entry in entries:
        row = raw[entry["id"]]
        meta = row.get("metadata", {})
        if entry["audio_url"] != row.get("audio_url"):
            raise ValueError("Manifest audio URL differs from original metadata")
        rows.append({**entry, "genre": "all", "lyrics": meta.get("prompt", ""),
                     "caption": captions.get(row["id"], ""),
                     "original_tags": meta.get("tags", ""),
                     "duration": float(meta.get("duration", 0) or 0),
                     "lyrics_verified": False, "style_verified": False,
                     "training_ready": False})
    return {"source_revision": REVISION, "scope": "full_dataset_unfiltered", "samples": rows}
