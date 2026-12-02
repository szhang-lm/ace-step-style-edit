"""Execute a budgeted language-model editing loop with versioned audio evidence."""

import argparse
import importlib.util
import json
from pathlib import Path

from executor import PROFILES, ROOT, RUNNER_DIR, make_row
from feedback import validate_report
from lm_policy import LanguagePolicy
from schema import fingerprint
from source_audio import report_fingerprint, validate_source_report

HERE = Path(__file__).resolve().parent


def main():
    """Support asynchronous audio inspection; resume only with an actual matching report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--song", default="Time")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--source-analysis", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--lm-device", default="cpu")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / "ACE-Step-1.5/experiments/data/covers80_dynamic/manifest_asr.json"
    record = next(r for r in json.loads(manifest.read_text())["pairs"] if r["song"] == args.song)
    source = ROOT / "ACE-Step-1.5" / record["version_a"]
    source_analysis = json.loads(args.source_analysis.read_text())
    validate_source_report(source_analysis, source, require_understanding=True)
    analysis_hash = report_fingerprint(source_analysis)
    state_path = args.session / "session.json"
    args.session.mkdir(parents=True, exist_ok=True)
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if (state["user_text"], state["song"], state["seed"]) != (args.text, args.song, args.seed):
            raise ValueError("Cannot change user intent or source within a resumed session")
        if state.get("source_analysis_sha256") != analysis_hash:
            raise ValueError("Source analysis changed; start a new session with the revised report")
    policy = LanguagePolicy(adapter=args.adapter, device=args.lm_device)
    if not state_path.is_file():
        plan, raw = policy.plan(args.text, source_analysis)
        semantic = plan["requirements"]
        state = {"user_text": args.text, "song": args.song, "seed": args.seed,
                 "source_analysis": source_analysis, "source_analysis_sha256": analysis_hash,
                 "initial_plan": plan,
                 "requirements": semantic, "normalization_raw": raw,
                 "requirements_sha256": fingerprint(semantic), "history": [], "max_generations": 3,
                 "status": "planned", "complete_success": False}
    semantic = state["requirements"]
    if semantic["action"] == "clarify":
        state["status"] = "clarification_required"
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        print(semantic["clarification"])
        return
    action = {"action": "edit", "profile": "source_medium", "extra_caption": ""}
    if state["history"]:
        if not args.report:
            raise ValueError("Need actual audio feedback before another generation")
        report = json.loads(args.report.read_text())
        validate_report(semantic, report)
        previous = state["history"][-1]
        if report["job_id"] != previous["job_id"] or report["audio_path"] != previous["wav"]:
            raise ValueError("Feedback does not refer to the most recent generated audio")
        action, raw = policy.correct(semantic, report, state["history"],
                                    state["max_generations"] - len(state["history"]),
                                    source_analysis=source_analysis)
        state["last_correction"] = {"action": action, "raw_output": raw, "report": report}
        if action["action"] != "edit":
            state["status"] = action["action"]
            state["complete_success"] = all(c["status"] == "satisfied" for c in report["checks"])
            if action["action"] == "rollback":
                state["selected_job_id"] = state["history"][-2]["job_id"] if len(state["history"]) > 1 else None
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
            print(json.dumps(state["last_correction"], ensure_ascii=False))
            return
    if len(state["history"]) >= state["max_generations"]:
        raise ValueError("Generation budget exhausted")
    row = make_row(semantic, record, args.seed, action["profile"], action["extra_caption"],
                   target_caption=state["initial_plan"]["generator_input"]["caption"])
    row["source_analysis_sha256"] = analysis_hash
    row["request_id"] = "loop_session"
    if row["job_id"] in {item["job_id"] for item in state["history"]}:
        state["status"] = "stop_repeated_execution"
        state["complete_success"] = False
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        print("Repeated deterministic execution stopped; no additional generation counted.")
        return
    state["next_execution"] = row
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    if not args.run:
        print("Execution plan saved; no audio generated.")
        return
    spec = importlib.util.spec_from_file_location("audited_dual_runner", RUNNER_DIR / "run_sweep_dual.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    handler, runtime = runner.initialize(args.gpu)
    result = runner.generate_one(handler, runtime, row, args.session)
    state["history"].append({"job_id": result["job_id"], "wav": result["wav"],
                             "profile": action["profile"], "caption": result["caption"]})
    state["status"] = "awaiting_audio_inspection"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    print(f"Generated {result['wav']}; real audio report required for the next round.")


if __name__ == "__main__":
    main()
