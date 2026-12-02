"""Export reviewed source-aware plans into the existing instruction LoRA trainer."""

import argparse
import json
from pathlib import Path

from planning import planning_messages, validate_plan
from source_audio import report_fingerprint


def main():
    """Require real source reports and reviewed targets; keep family/song splits explicit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text())
    output = {"train": [], "validation": [], "test": []}
    families = {}
    songs = {}
    seen = set()
    base = args.annotations.resolve().parent
    for row in annotations:
        if row["review_status"] != "human_confirmed":
            raise ValueError("Formal planning data requires confirmed semantic labels")
        split = row["split"]
        if split not in output or row["id"] in seen:
            raise ValueError("Invalid split or duplicate annotation ID")
        seen.add(row["id"])
        if families.setdefault(row["family_id"], split) != split:
            raise ValueError("Paraphrases of a semantic family leak across splits")
        if songs.setdefault(row["song_id"], split) != split:
            raise ValueError("Source songs leak across the formal train/validation/test split")
        report_path = Path(row["source_report"])
        if not report_path.is_absolute():
            report_path = base / report_path
        report = json.loads(report_path.read_text())
        target = validate_plan(row["target"], report)
        conversation = planning_messages(row["user_text"], report, row.get("history"))
        conversation.append({"role": "assistant", "content": json.dumps(target, ensure_ascii=False)})
        output[split].append({"id": row["id"], "family_id": row["family_id"],
                              "song_id": row["song_id"], "messages": conversation, "target": target,
                              "source_report_sha256": report_fingerprint(report),
                              "review_status": row["review_status"]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in output.items():
        path = args.output_dir / f"planning_{split}.jsonl"
        if path.exists():
            raise FileExistsError(f"Refuse to replace reviewed data: {path}")
    for split, rows in output.items():
        (args.output_dir / f"planning_{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(json.dumps({split: len(rows) for split, rows in output.items()}))


if __name__ == "__main__":
    main()
