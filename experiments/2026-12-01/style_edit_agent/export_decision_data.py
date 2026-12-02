"""Export reviewed next-action labels from the runtime's exact decision inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from agent_policy import validate_decision
from native_tool_calls import target_text


def export(annotations_path, split_path, output_dir):
    annotations_path = annotations_path.resolve()
    base = annotations_path.parent
    annotations = json.loads(annotations_path.read_text())
    if not annotations:
        raise ValueError("No reviewed decision annotations")
    split = json.loads(split_path.read_text())
    song_splits = {r["song_id"]: r["split"] for r in split["songs"]}
    output = {key: [] for key in ("train", "validation", "test")}
    families, trajectories, seen = {}, {}, set()

    def path_for(value):
        path = Path(value)
        return path if path.is_absolute() else base / path

    for row in annotations:
        if row["review_status"] != "human_confirmed" or not row.get("reviewer"):
            raise ValueError("Decision labels need a named reviewer and confirmation")
        if row["id"] in seen:
            raise ValueError("Duplicate decision annotation ID")
        seen.add(row["id"])
        partition = row["split"]
        if partition not in output or song_splits.get(row["song_id"]) != partition:
            raise ValueError("Song assignment differs from the prepared split")
        trajectory = path_for(row["trajectory_path"]).resolve(strict=True)
        records = [json.loads(line) for line in trajectory.read_text().splitlines() if line.strip()]
        matches = [r for r in records if r["decision_index"] == row["decision_index"]]
        if len(matches) != 1:
            raise ValueError("Missing or duplicate decision index")
        record = matches[0]
        if record["schema_version"] != "agent_decision_record_v1":
            raise ValueError("Unsupported trajectory record")
        messages = record["messages"]
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("Unexpected decision input format")
        payload = json.loads(messages[1]["content"])
        if payload["task_state"].get("song_id") != row["song_id"]:
            raise ValueError("Recorded input is not bound to the annotated source song")
        target = validate_decision(row["target"], payload["available_tools"])
        if families.setdefault(row["family_id"], partition) != partition:
            raise ValueError("Semantic families leak across splits")
        trajectory_id = hashlib.sha256(str(trajectory).encode()).hexdigest()
        if trajectories.setdefault(trajectory_id, partition) != partition:
            raise ValueError("Trajectory decisions leak across splits")
        evidence = []
        for value in row.get("evidence_paths", []):
            path = path_for(value).resolve(strict=True)
            if not path.is_file():
                raise ValueError("Decision evidence must refer to a real file")
            evidence.append({"path": str(path),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if not evidence:
            raise ValueError("Reviewed decisions need actual execution/review evidence")
        output[partition].append({
            "id": row["id"], "family_id": row["family_id"], "song_id": row["song_id"],
            "trajectory_id": trajectory_id, "decision_index": row["decision_index"],
            "messages": messages + [{"role": "assistant",
                                     "content": (target_text(target) if record.get("invocation_format") == "qwen_native_tools"
                                                 else json.dumps(target, ensure_ascii=False))}],
            "invocation_format": record.get("invocation_format", "json_action"),
            **({"chat_template_tools": record["chat_template_tools"]} if record.get("chat_template_tools") else {}),
            "target": target, "review_status": row["review_status"], "reviewer": row["reviewer"],
            "trajectory_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
            "evidence": evidence,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / f"decisions_{key}.jsonl").exists() for key in output):
        raise FileExistsError("Choose a new output directory; do not replace reviewed data")
    for key, rows in output.items():
        (output_dir / f"decisions_{key}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return {key: len(rows) for key, rows in output.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--song-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.annotations, args.song_split, args.output_dir)))


if __name__ == "__main__":
    main()
