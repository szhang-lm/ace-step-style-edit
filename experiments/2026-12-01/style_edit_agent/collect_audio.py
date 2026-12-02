"""Collect only complete, audited audio results; refuse missing or mismatched jobs."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    """Preserve the plan order in both generated results and later listening tables."""
    plan = json.loads((HERE / "pilot_plan.json").read_text())
    rows = []
    for planned in plan["rows"]:
        path = HERE / "pilot/jobs" / planned["job_id"] / "result.json"
        row = json.loads(path.read_text())
        wav = Path(row["wav"])
        if not wav.is_absolute():
            wav = HERE / wav
        if row["job_id"] != planned["job_id"] or not wav.is_file():
            raise ValueError(f"Invalid generated job: {planned['job_id']}")
        row["wav"] = str(wav.resolve())
        if row["requirements_sha256"] != planned["requirements_sha256"]:
            raise ValueError("Acceptance checklist changed during generation")
        rows.append(row)
    (HERE / "pilot/generation.json").write_text(json.dumps({**plan, "rows": rows},
                                                            ensure_ascii=False, indent=2))
    print(f"complete_generation={len(rows)}/{len(plan['rows'])}")


if __name__ == "__main__":
    main()
