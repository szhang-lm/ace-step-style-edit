"""Collect official-runtime feedback candidates on train and development songs."""

import hashlib
import json
from pathlib import Path

from build_automated_stage1 import make_plan
from executor import make_row
from prepare_pilot import requirements

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"


def main():
    """Freeze four profiles and two target styles, retaining exact source reports."""
    records = {r["song"]: r for r in json.loads((ACE / "experiments/data/covers80_dynamic/manifest_asr.json").read_text())["pairs"]}
    rows = []
    for song, split in [("America", "train"), ("Between_The_Bars", "train"),
                        ("Time", "validation"), ("The_Boxer", "validation")]:
        paths = [HERE / "data/source_reports" / (song + suffix) for suffix in ("_omni_caption.json", "_omni_caption_cpu.json")]
        path = next(p for p in paths if p.exists())
        report = json.loads(path.read_text())
        for genre, chinese in [("jazz", "爵士"), ("rock", "摇滚")]:
            req = requirements(genre, preserve=["lyrics", "main_melody"])
            plan = make_plan(req, report)
            for arm, profile in zip("ABCD", ["source_medium", "original_start_17pct",
                                              "original_start_36pct", "original_start_50pct"]):
                row = make_row(req, records[song], 20261201, profile,
                               target_caption=plan["generator_input"]["caption"], execution_backend="official")
                row.update(song_id=song, split=split, request_id=genre, arm=arm,
                    user_text=f"改成{chinese}，歌词和主唱旋律保留。", source_relative_plan=plan,
                    source_report=str(path), lyrics_status="historical_ASR_not_human_verified",
                    comparison_scope="training_and_development_only")
                row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
                rows.append(row)
    output = HERE / "agent_official_v2/candidates"
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    plan = {"protocol": "official_runtime_feedback_candidates_v2", "rows": rows,
        "commit": "ca1e85fe9430179831e6bc6be790c332190a3866",
        "snapshot": str(HERE / "official_baseline_v1/official_snapshot"),
        "training_songs": ["America", "Between_The_Bars"], "development_songs": ["Time", "The_Boxer"],
        "human_verified": 0, "final_test": False}
    path = output / "plan.json"
    encoded = json.dumps(plan, ensure_ascii=False, indent=2)
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError("Frozen plan changed")
    path.write_text(encoded)
    print(f"prepared {len(rows)} official feedback candidates")


if __name__ == "__main__":
    main()
