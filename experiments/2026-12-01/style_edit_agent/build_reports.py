"""Merge complete independent measurements and prepare per-requirement audio review."""

import json
from pathlib import Path

from audio_report import build_report

HERE = Path(__file__).resolve().parent


def merged_scores(output, name, expected):
    """Require one measurement per job and preserve missing-result failures."""
    single = output / f"{name}.json"
    files = [single] if single.exists() else sorted(output.glob(f"{name}_shard*.json"))
    rows = [row for path in files for row in json.loads(path.read_text())]
    by_id = {row["job_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != expected:
        raise ValueError(f"Missing, unexpected, or duplicate {name} scores")
    return by_id


def main():
    """Write honest uncalibrated reports; human/audio-model review is a later input."""
    output = HERE / "pilot"
    rows = json.loads((output / "generation.json").read_text())["rows"]
    ids = {row["job_id"] for row in rows}
    acoustic = merged_scores(output, "acoustic_scores", ids)
    lyrics = merged_scores(output, "asr_scores", ids)
    directory = output / "reports"
    directory.mkdir(exist_ok=True)
    reports = []
    for row in rows:
        report = build_report(row, acoustic[row["job_id"]], lyrics[row["job_id"]])
        (directory / (row["job_id"] + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        reports.append(report)
    (output / "reports.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    (output / "review_template.json").write_text(json.dumps(
        {"purpose": "Listen to actual audio, fill per-check status and supporting evidence.",
         "reports": reports}, ensure_ascii=False, indent=2))
    print(f"prepared_reports={len(reports)}; no automatic success labels")


if __name__ == "__main__":
    main()
