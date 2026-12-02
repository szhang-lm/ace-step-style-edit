"""Build disclosed grammar instruction/action supervision from real source reports."""

import copy
import hashlib
import json
from pathlib import Path

from automated_labels import content_hash, validate_training_label
from native_tool_calls import input_for, target_text
from planning import validate_plan
from prepare_pilot import requirements
from song_edit_tools import SongEditTools
from source_audio import report_fingerprint, validate_source_report

HERE = Path(__file__).resolve().parent


def families():
    styles = {"爵士": "jazz", "摇滚": "rock", "民谣": "folk", "电子": "electronic",
              "古典": "classical", "布鲁斯": "blues"}
    variants = [
        ("", {}, ""),
        ("，歌词和主旋律保留", {"preserve": ["lyrics", "main_melody"]}, ""),
        ("，轻柔一点，保留歌词", {"attributes": ["gentle"], "preserve": ["lyrics"]}, "gentle"),
        ("，有力量一些，主旋律别改", {"attributes": ["powerful"], "preserve": ["main_melody"]}, "powerful"),
        ("，钢琴为主，鼓轻一点，歌词和主旋律保留",
         {"instruments": ["piano"], "rhythm": ["light drums"], "preserve": ["lyrics", "main_melody"]}, ""),
        ("，避免重鼓，保留歌词", {"avoid": ["heavy drums"], "preserve": ["lyrics"]}, ""),
        ("，电吉他突出，歌词别改", {"instruments": ["electric guitar"], "preserve": ["lyrics"]}, ""),
        ("，只做轻度编辑，保留主旋律", {"strength": "light", "preserve": ["main_melody"]}, ""),
        ("，原声吉他突出，不要电吉他，歌词和主旋律保留",
         {"instruments": ["acoustic guitar"], "avoid": ["electric guitar"], "preserve": ["lyrics", "main_melody"]}, "")]
    index = 0
    for chinese, english in styles.items():
        for suffix, options, _ in variants:
            req = requirements(english, **options)
            family = content_hash(req)[:16]
            yield index, family, ["改成" + chinese + suffix + "。", "把这个片段换成" + chinese + "风格" + suffix + "。"], req
            index += 1


def make_plan(req, report):
    changes = [{"feature": "style", "current": report["features"]["style"]["value"],
                "target": req["target_style"], "operation": "change"},
               {"feature": "arrangement", "current": report["features"]["arrangement"]["value"],
                "target": " ".join(req["style_attributes"] + [req["target_style"], "accompaniment"]),
                "operation": "change"}]
    parts = ["A vocal song in " + req["target_style"] + " style."]
    for field, feature, wording in [("style_attributes", "style", "Character"),
                                   ("instrument_preferences", "instruments", "Emphasize"),
                                   ("rhythm_preferences", "rhythm", "Rhythm"),
                                   ("avoid", "arrangement", "Avoid")]:
        if req[field]:
            parts.append(wording + ": " + ", ".join(req[field]) + ".")
            if feature not in {"style", "arrangement"}:
                changes.append({"feature": feature, "current": report["features"][feature]["value"],
                                "target": ", ".join(req[field]), "operation": "change"})
    for feature in req["preserve"]:
        phrase = "original lyrics in their original order" if feature == "lyrics" else "original main vocal melody"
        changes.append({"feature": feature, "current": report["features"][feature]["value"],
                        "target": phrase, "operation": "preserve"})
        parts.append("Retain the " + phrase + ".")
    return validate_plan({"requirements": req, "change_plan": changes,
                          "generator_input": {"caption": " ".join(parts)}}, report)


def main():
    directory = HERE / "data/automated_stage1_v1"
    if directory.exists():
        raise FileExistsError("Use a new data version")
    songs = json.loads((HERE / "data/week1/song_split.json").read_text())["songs"]
    output = {"train": [], "validation": []}
    for song in songs:
        if song["split"] == "test":
            continue
        split = song["split"]
        paths = [HERE / "data/source_reports" / (song["song_id"] + suffix)
                 for suffix in ["_omni_caption.json", "_omni_caption_cpu.json"]]
        path = next(path for path in paths if path.exists())
        report = json.loads(path.read_text())
        validate_source_report(report, song["source_path"], require_understanding=True)
        summary = {key: value for key, value in report.items() if key != "model_response"}
        definitions = SongEditTools({}, directory, None, generation_gpu=0).definitions()
        for index, family, texts, req in families():
            # Actual semantic families, not renamed copies, stay within one partition.
            if (index % 5 == 1) != (split == "validation"):
                continue
            plan = make_plan(req, summary)
            for text_index, text in enumerate(texts):
                state = {"song_id": song["song_id"], "user_text": text,
                         "source_path": report["source_path"], "source_sha256": report["source_sha256"],
                         "seed": 20261201, "audio_versions": {}, "evaluation_reports": {},
                         "max_generations": 3, "generations_used": 0, "max_decisions": 20,
                         "decisions_used": 0, "history": [], "observations": []}
                stages = [("read_source", "analyze_source", {}),
                          ("plan", "plan_edit", {"plan": plan}),
                          ("execute", "generate_edit", {"profile": "source_medium"})]
                for stage, tool, arguments in stages:
                    if stage == "plan":
                        state.update(source_analysis=summary, source_analysis_sha256=report_fingerprint(report))
                    if stage == "execute":
                        state.update(current_plan=plan, requirements=req)
                    target = {"action": "tool_call", "tool": tool, "arguments": arguments, "message": "执行已验证的任务步骤"}
                    model_input = input_for(copy.deepcopy(state), definitions)
                    row = {"id": f"{song['song_id']}_{family}_{text_index}_{stage}",
                           "family_id": family, "song_id": song["song_id"], "target": target,
                           **model_input, "review_status": "automatically_validated",
                           "source_report_sha256": report_fingerprint(report),
                           "automatic_validation": {"protocol": "authored_grammar_source_bound_v1",
                              "target_sha256": content_hash(target), "grammar_requirements_sha256": content_hash(req),
                              "source_report_path": str(path), "source_report_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                           "provenance": "agent_authored_controlled_grammar; source_description_from_real_audio_model",
                           "limits": ["No human labels or subjective judgement.",
                                      "Default execution profile is not learned optimality.",
                                      "No candidate audio or successful feedback is claimed."]}
                    row["messages"].append({"role": "assistant", "content": target_text(target)})
                    validate_training_label(row)
                    output[split].append(row)
    directory.mkdir()
    for split, rows in output.items():
        (directory / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    manifest = {"counts": {key: len(rows) for key, rows in output.items()}, "human_confirmed": 0,
                "protocol": "authored_grammar_source_bound_v1", "audio_outputs_in_dataset": 0,
                "scope": "stage1_initial_planning_and_legal_calls; not_feedback_or_general_user_accuracy"}
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
