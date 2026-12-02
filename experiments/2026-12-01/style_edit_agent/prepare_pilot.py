"""Prepare a small executed-action pilot, keeping listening and table order identical."""

import hashlib
import json
from pathlib import Path

from executor import ROOT, make_row
from schema import validate

HERE = Path(__file__).resolve().parent


def requirements(style, attributes=None, instruments=None, rhythm=None, avoid=None,
                 preserve=None, strength=None, clarification=None):
    """Build explicit seed labels; they still require human semantic review."""
    return validate({"action": "clarify" if clarification else "edit", "target_style": style,
                     "style_attributes": attributes or [], "instrument_preferences": instruments or [],
                     "rhythm_preferences": rhythm or [], "avoid": avoid or [],
                     "preserve": preserve or [], "scope": "whole_clip", "strength": strength,
                     "clarification": clarification})


def prepare_audio_plan():
    """Compare raw text, normalization and actual source-condition alternatives."""
    manifest = ROOT / "ACE-Step-1.5/experiments/data/covers80_dynamic/manifest_asr.json"
    records = {row["song"]: row for row in json.loads(manifest.read_text())["pairs"]}
    requests = [
        ("gentle_jazz", "改成轻柔爵士，钢琴和低音提琴为主，鼓轻一点，歌词和主旋律保留。",
         requirements("jazz", ["gentle"], ["piano", "double bass"], ["light drums"],
                      preserve=["lyrics", "main_melody"])),
        ("powerful_rock", "换成有力量的摇滚，电吉他和鼓突出一些，歌词和主旋律别改。",
         requirements("rock", ["powerful"], ["electric guitar"], ["prominent drums"],
                      preserve=["lyrics", "main_melody"]))]
    rows = []
    for song in ("Time", "The_Boxer"):
        for request_id, user_text, semantic in requests:
            for letter, profile in (("A", "source_medium"), ("B", "source_medium"),
                                    ("C", "source_weak"), ("D", "source_strong")):
                row = make_row(semantic, records[song], 20261201, profile)
                row.update(request_id=request_id, user_text=user_text, listening_label=letter,
                           arm=letter, lyrics_status="historical_asr_not_human_verified")
                if letter == "A":
                    row["caption"] = user_text
                row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
                rows.append(row)
    plan = {"protocol": "style_edit_agent_action_pilot_v1", "rows": rows,
            "outputs_planned": len(rows), "description": "Executed candidates, not trained feedback.",
            "arm_order": ["A", "B", "C", "D"],
            "arm_meanings": {"A": "raw Chinese request; source_medium",
                             "B": "normalized English caption; source_medium",
                             "C": "normalized English caption; source_weak",
                             "D": "normalized English caption; source_strong"},
            "limitations": ["Only two development songs and one seed.",
                            "Historical lyrics have not been manually verified.",
                            "Instrument and main-melody satisfaction are not established by CLAP/chroma.",
                            "Different captions also change language; this pilot cannot isolate normalization.",
                            "No feedback training success is claimed from candidate generation."]}
    (HERE / "pilot_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(f"planned_audio_outputs={len(rows)}")


def main():
    """Create the pilot inputs without loading any model or changing old outputs."""
    prepare_audio_plan()


if __name__ == "__main__":
    main()
