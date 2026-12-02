"""Freeze module-only strength and reference interventions without new training."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    """Reuse each generated strength-one control and vary one reference factor."""
    source = HERE / "style_module_v1/pilot_v2/generation"
    plan = json.loads((source / "generation.json").read_text())
    selected = [r for r in plan["rows"] if r["arm"] == "D"]
    output = HERE / "style_module_v1/pilot_v2/ablations"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    rows = []
    runtime_keys = {"wav", "actual_nfe", "decoder_calls", "runtime_file", "runtime_sha256", "runner_sha256",
                    "official_commit", "generation_params", "effective_model_is_turbo", "dcw_resolved", "torch",
                    "seed_policy", "audio_sha256", "pilot_runner_sha256", "checkpoint_sha256"}
    for item in selected:
        wrong = next(r for r in selected if r["original_song"] != item["original_song"] and r["direction"] == item["direction"])
        for arm, strength, mode in [("A", 0, "correct"), ("B", .5, "correct"), ("C", 1, "correct"),
                                     ("D", 1.5, "correct"), ("E", 1, "removed"), ("F", 1, "wrong_song")]:
            row = {k: v for k, v in item.items() if k not in runtime_keys}
            row.update(arm=arm, style_strength=strength, reference_mode=mode,
                reference_tensor=wrong["reference_tensor"] if mode == "wrong_song" else item["reference_tensor"],
                inference_reference=wrong["target_style_reference"] if mode == "wrong_song" else item["target_style_reference"])
            row.pop("job_id")
            row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
            if arm == "C":
                reused = {**item, **row, "reused_from_job_id": item["job_id"], "reused_from": str(source)}
                job = output / "jobs" / row["job_id"]
                job.mkdir(parents=True, exist_ok=True)
                (job / "result.json").write_text(json.dumps(reused, ensure_ascii=False, indent=2))
            rows.append(row)
    encoded = json.dumps({**plan, "rows": rows, "protocol": "module_strength_and_reference_ablation_v2",
        "arm_descriptions": {"A": "strength_0", "B": "strength_0.5", "C": "strength_1_reused",
             "D": "strength_1.5", "E": "reference_latents_zeroed", "F": "different_song_reference"},
        "wrong_reference_genre": "not_labeled_do_not_claim_wrong_genre"}, ensure_ascii=False, indent=2)
    path = output / "plan.json"
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError("Frozen ablation plan changed")
    path.write_text(encoded)
    print(f"prepared {len(rows)} ablation measurements; reused {len(selected)} control WAVs")


if __name__ == "__main__":
    main()
