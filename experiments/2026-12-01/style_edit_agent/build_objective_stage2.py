"""Supervise feedback actions using real, independently measured candidate audio."""

import copy
import argparse
import hashlib
import json
from pathlib import Path

from automated_labels import content_hash, validate_training_label
from native_tool_calls import input_for, feedback_input_for, target_text
from objective_preferences import preferred, teaching_decision
from schema import fingerprint
from song_edit_tools import SongEditTools
from source_audio import audio_hash

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=HERE / "feedback_candidates_v1/objective_results.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "data/objective_stage2_v1")
    parser.add_argument("--compact-feedback", action="store_true")
    parser.add_argument("--teaching-rule", choices=["measured_alternative_v2", "measured_style_guard_v3"],
                        default="measured_alternative_v2")
    parser.add_argument("--execution-backend", choices=["legacy", "official"], default="legacy")
    parser.add_argument("--train-genre", default="jazz")
    parser.add_argument("--validation-genre", default="rock")
    parser.add_argument("--budget-values", default="3")
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if directory.exists():
        raise FileExistsError("Choose new version")
    evidence = args.evidence.resolve()
    rows = json.loads(evidence.read_text())["rows"]
    measured_candidate_audio = len(rows)
    budgets = [int(value) for value in args.budget_values.split(",")]
    if not budgets or any(value not in {1, 2, 3} for value in budgets):
        raise ValueError("Feedback budgets must be 1,2,3")
    output = {"train": [], "validation": []}
    groups = {}
    for row in rows:
        groups.setdefault((row["song_id"], row["request_id"]), []).append(row)
    for (song, request), candidates in groups.items():
        first = candidates[0]
        split = first["split"]
        # Entire feedback semantic families remain disjoint: jazz training, rock validation.
        if (split == "train" and first["genre"] != args.train_genre) or (split == "validation" and first["genre"] != args.validation_genre):
            continue
        source = json.loads(Path(first["source_report"]).read_text())
        summary = {k: v for k, v in source.items() if k != "model_response"}
        definitions = SongEditTools({}, directory, None, generation_gpu=0,
                                   execution_backend=args.execution_backend).definitions()
        for initial, budget in [(candidate, budget) for candidate in candidates for budget in budgets]:
            state = {"song_id": song, "user_text": initial["user_text"], "source_path": initial["source"],
                     "source_sha256": initial["source_sha256"], "source_analysis": summary,
                     "current_plan": initial["source_relative_plan"], "requirements": initial["requirements"],
                     "requirements_sha256": fingerprint(initial["requirements"]), "history": [], "observations": [],
                     "audio_versions": {}, "objective_reports": {}, "evaluation_reports": {},
                     "generations_used": 1, "max_generations": budget, "decisions_used": 0, "max_decisions": 20,
                     "evaluation_preference": "objective_only; choose a partial result using real measured evidence",
                     "execution_backend": args.execution_backend}
            def version(row):
                return {"path": row["wav"], "sha256": audio_hash(row["wav"]),
                        "profile": row["execution_profile"], "seed": row["seed"], "caption": row["caption"]}
            def measurement(row):
                return {key: row[key] for key in ["job_id", "coverage", "word_error_rate", "insertions",
                        "deletions", "substitutions", "genre_gain", "genre_margin", "chroma_similarity"]}
            state["audio_versions"][initial["job_id"]] = version(initial)
            for stage in range(5):
                decision = teaching_decision(state, candidates, args.teaching_rule)
                model_input = (feedback_input_for(copy.deepcopy(state), definitions)
                               if args.compact_feedback else input_for(copy.deepcopy(state), definitions))
                row = {"id": f"{song}_{request}_{initial['arm']}_budget{budget}_step{stage}",
                       "family_id": content_hash(initial["requirements"]), "song_id": song,
                       "trajectory_id": f"scripted_{song}_{request}_{initial['arm']}_budget{budget}",
                       **model_input, "target": decision, "review_status": "automatically_validated",
                       "automatic_validation": {"protocol": "real_objective_feedback_v1",
                         "teaching_rule": args.teaching_rule,
                         **({"evidence_state": copy.deepcopy(state)} if args.compact_feedback else {}),
                         "target_sha256": content_hash(decision), "request_id": request,
                         "objective_results_path": str(evidence), "objective_results_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()},
                       "provenance": "scripted_states_from_real_audio; oracle_action_from_disclosed_Pareto_and_equal_rank_preference",
                       "limits": ["No autonomous or human-verified trajectory claim.",
                                  "Unobserved candidate metrics are used only for offline teaching labels, never model input.",
                                  "Proxy preference is not a precise perceptual quality score."]}
                row["messages"].append({"role": "assistant", "content": target_text(decision)})
                validate_training_label(row)
                output[split].append(row)
                state["history"].append({"decision": decision})
                tool = decision["tool"]
                if tool == "measure_objective":
                    candidate = next(r for r in candidates if r["job_id"] == decision["arguments"]["audio_id"])
                    state["objective_reports"][candidate["job_id"]] = measurement(candidate)
                elif tool == "generate_edit":
                    candidate = next(r for r in candidates if r["execution_profile"] == decision["arguments"]["profile"])
                    state["audio_versions"][candidate["job_id"]] = version(candidate)
                    state["generations_used"] += 1
                elif tool == "compare_versions":
                    state["comparison_observed"] = True
                else:
                    break
    for split in output:
        seeds = [json.loads(x) for x in (HERE / f"data/automated_stage1_v1/{split}.jsonl").read_text().splitlines()]
        # Retain initial planning behavior; mixing count is disclosed and deterministic.
        output[split] += seeds[:len(output[split])]
    directory.mkdir()
    for split, rows in output.items():
        (directory / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    manifest = {"counts": {key: len(rows) for key, rows in output.items()}, "human_confirmed": 0,
                "protocol": "real_objective_feedback_v1", "measured_candidate_audio": measured_candidate_audio,
                "teaching_rule": args.teaching_rule, "execution_backend": args.execution_backend,
                "generation_budget_values": budgets,
                "feedback_semantic_split": f"{args.train_genre}_train_{args.validation_genre}_validation", "scope": "objective_proxy_feedback_action_supervision"}
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
