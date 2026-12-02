"""Prepare existing cover pairs and integration outputs for independent ASR."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"


def write_json(path, value):
    """Write a reproducible manifest; reject silently changing an existing plan."""
    encoded = json.dumps(value, ensure_ascii=False, indent=2)
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError(f"Existing plan differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded)


def main():
    """Reuse source and target WAVs; never regenerate or relabel target styles."""
    manifest_path = ACE / "experiments/data/covers80_dynamic/manifest_asr.json"
    manifest = json.loads(manifest_path.read_text())
    rows = []
    for pair in manifest["pairs"]:
        source = (ACE / pair["version_a"]).resolve(strict=True)
        target = (ACE / pair["version_b"]).resolve(strict=True)
        lyrics = pair.get("transcript_a", "").strip()
        if not lyrics:
            raise ValueError(f"Missing historical source transcript: {pair['song']}")
        row = {"song": pair["song"], "source": str(source), "wav": str(target),
               "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "audio_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
               "lyrics": lyrics, "asr_language": "English", "seed": 20261201,
               "genre": "unknown", "arm": "existing_target", "request_id": "pair_audit",
               "original_split": pair["split"], "target_genre_verified": False,
               "purpose": "data_quality_audit_not_generated_edit"}
        row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
        rows.append(row)
    output = HERE / "style_module_v1/data_quality_v2"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    write_json(output / "generation.json", {
        "protocol": "existing_covers80_unprompted_ASR_audit_v2", "rows": rows,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "target_genre_labels": 0, "human_verified": 0})
    smoke = HERE / "style_module_v1/smoke/integration_generation"
    jobs = [json.loads(p.read_text()) for p in sorted((smoke / "jobs").glob("*/result.json"))]
    jobs.sort(key=lambda row: row["arm"])
    if [row["arm"] for row in jobs] != list("ABCD"):
        raise ValueError("Expected four completed integration arms A/B/C/D")
    (smoke / "logs").mkdir(exist_ok=True)
    write_json(smoke / "generation.json", {
        "protocol": "style_integration_only_not_effectiveness", "rows": jobs,
        "independent_songs": 1, "training_song_used": True,
        "arm_descriptions": {"A": "official_no_adapter", "B": "jointly_trained_LoRA_style_strength_zero",
                             "C": "same_joint_checkpoint_correct_disjoint_reference",
                             "D": "same_joint_checkpoint_source_reference"}})
    print(json.dumps({"ASR_audit_pairs": len(rows), "integration_samples": len(jobs)}))


if __name__ == "__main__":
    main()
