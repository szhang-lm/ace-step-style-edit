"""Prepare source reports from actual audio; leave music features pending analysis."""

import argparse
import json
from pathlib import Path

from source_audio import inspect_file, validate_source_report

HERE = Path(__file__).resolve().parent


def main():
    """Create a metadata baseline without fabricating source style or instrumentation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=HERE / "pilot_plan.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "data/source_reports")
    args = parser.parse_args()
    rows = json.loads(args.plan.read_text())["rows"]
    sources = {row["song"]: row["source"] for row in rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for song, path in sources.items():
        target = args.output_dir / f"{song}.json"
        if target.exists():
            validate_source_report(json.loads(target.read_text()), path)
            print(f"kept_existing_report={song}")
            continue
        report = inspect_file(path)
        validate_source_report(report, path)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"source={song} duration={report['duration_seconds']} status=metadata_only")


if __name__ == "__main__":
    main()
