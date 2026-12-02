"""Validate authored grammar supervision without pretending it was human reviewed."""

import hashlib
import json
from pathlib import Path

from agent_policy import validate_decision
from planning import validate_plan
from source_audio import report_fingerprint, validate_source_report


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_training_label(row):
    if row.get("review_status") == "human_confirmed":
        return
    if row.get("review_status") != "automatically_validated":
        raise ValueError("Training labels must be human confirmed or explicitly automatically validated")
    validation = row.get("automatic_validation", {})
    if validation.get("protocol") == "real_objective_feedback_v1":
        validate_feedback_label(row)
        return
    if validation.get("protocol") != "authored_grammar_source_bound_v1":
        raise ValueError("Unsupported automatic validation protocol")
    target = row["target"]
    if validation.get("target_sha256") != content_hash(target):
        raise ValueError("Target changed after automatic validation")
    evidence = Path(validation["source_report_path"])
    if hashlib.sha256(evidence.read_bytes()).hexdigest() != validation["source_report_file_sha256"]:
        raise ValueError("Source report evidence changed")
    report = json.loads(evidence.read_text())
    validate_source_report(report, require_understanding=True)
    if report_fingerprint(report) != row["source_report_sha256"]:
        raise ValueError("Source report version mismatch")
    payload = json.loads(row["messages"][-2]["content"])
    state = validation.get("evidence_state", payload["task_state"])
    if state.get("song_id") != row["song_id"] or state.get("source_path") != report["source_path"]:
        raise ValueError("Training state refers to another song")
    from native_tool_calls import target_text
    if row["messages"][-1]["content"] != target_text(target):
        raise ValueError("Assistant supervision differs from validated target")
    validate_decision(target, payload["available_tools"])
    if state.get("source_analysis") is not None:
        validate_source_report(state["source_analysis"], report["source_path"], require_understanding=True)
    if target["tool"] == "plan_edit":
        plan = validate_plan(target["arguments"]["plan"], state["source_analysis"])
        if content_hash(plan["requirements"]) != validation["grammar_requirements_sha256"]:
            raise ValueError("Plan changed grammar-derived user requirements")
    elif target["tool"] == "generate_edit":
        plan = validate_plan(state["current_plan"], state["source_analysis"])
        if content_hash(plan["requirements"]) != validation["grammar_requirements_sha256"]:
            raise ValueError("Execution label changed user requirements")
        if target["arguments"] != {"profile": "source_medium"}:
            raise ValueError("Stage-one grammar labels use a disclosed default, not an optimal profile")
    elif target["tool"] != "analyze_source":
        raise ValueError("Stage-one grammar cannot validate a feedback decision")


def validate_feedback_label(row):
    from native_tool_calls import target_text
    from objective_preferences import teaching_decision
    from source_audio import audio_hash
    validation = row["automatic_validation"]
    if content_hash(row["target"]) != validation["target_sha256"]:
        raise ValueError("Feedback target changed")
    evidence = Path(validation["objective_results_path"])
    if hashlib.sha256(evidence.read_bytes()).hexdigest() != validation["objective_results_sha256"]:
        raise ValueError("Objective feedback evidence changed")
    rows = json.loads(evidence.read_text())["rows"]
    candidates = [r for r in rows if r["song_id"] == row["song_id"] and r["request_id"] == validation["request_id"]]
    if len(candidates) != 4:
        raise ValueError("Missing real feedback candidates")
    payload = json.loads(row["messages"][-2]["content"])
    state = validation.get("evidence_state", payload["task_state"])
    if row.get("invocation_format") == "qwen_native_feedback_tools":
        from native_tool_calls import feedback_input_for
        from song_edit_tools import SongEditTools
        expected = feedback_input_for(state, SongEditTools({}, Path('.'), None, generation_gpu=0,
            execution_backend=state.get("execution_backend", "legacy")).definitions())
        if row["messages"][:-1] != expected["messages"] or row["chat_template_tools"] != expected["chat_template_tools"]:
            raise ValueError("Compact feedback input differs from evidence state")
    validate_source_report(state["source_analysis"], state["source_path"], require_understanding=True)
    validate_plan(state["current_plan"], state["source_analysis"])
    if state["song_id"] != row["song_id"]:
        raise ValueError("Feedback state song mismatch")
    by_id = {r["job_id"]: r for r in candidates}
    for audio_id, version in state["audio_versions"].items():
        if audio_id not in by_id or audio_hash(version["path"]) != version["sha256"]:
            raise ValueError("Feedback audio missing or changed")
    for audio_id, report in state["objective_reports"].items():
        actual = by_id[audio_id]
        if any(report[key] != actual[key] for key in ["coverage", "word_error_rate", "genre_gain", "chroma_similarity"]):
            raise ValueError("Feedback metrics differ from real measurements")
    wanted = teaching_decision(state, candidates, validation.get("teaching_rule", "oracle_preference_v1"))
    if any(row["target"][key] != wanted[key] for key in ["action", "tool", "arguments"]):
        raise ValueError("Feedback label differs from disclosed objective teaching rule")
    if row["messages"][-1]["content"] != target_text(row["target"]):
        raise ValueError("Feedback assistant answer mismatch")
    validate_decision(row["target"], payload["available_tools"])
