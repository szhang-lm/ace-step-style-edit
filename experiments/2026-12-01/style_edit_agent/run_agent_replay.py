"""Compare learned decisions on cached real audio; never claim new live generation."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "agent_official_v2"


def prepare():
    """Freeze policy, evidence and budget ablations on the four development tasks."""
    tasks = [{"song": song, "genre": genre, "budget": budget, "variant": variant}
        for song in ["Time", "The_Boxer"] for genre in ["jazz", "rock"] for budget in [1, 2, 3]
        for variant in ["base", "planning", "rank", "guard", "guard_no_history", "guard_no_scores"]]
    for task in tasks:
        task["task_id"] = f"{task['song']}_{task['genre']}_b{task['budget']}_{task['variant']}"
    output = BASE / "replay"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    value = {"protocol": "cached_real_candidate_LM_decision_replay_v2", "tasks": tasks,
        "scope": "offline_feedback_policy_not_new_generation_or_end_to_end_system",
        "evidence_sha256": hashlib.sha256((BASE / "candidates/objective_results.json").read_bytes()).hexdigest(),
        "initial_plan": "fixed_source_aware_standard_plan; first_candidate_A_unmeasured",
        "seed_policy": "cached_candidates_same_seed; repeats_consume_budget",
        "human_verified": 0, "final_test": False}
    encoded = json.dumps(value, ensure_ascii=False, indent=2)
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError("Frozen replay plan changed")
    path.write_text(encoded)
    print(f"prepared {len(tasks)} offline policy conditions")


def run(args):
    """Use the same strict runtime with real cached generation and measurement callbacks."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from agent_runtime import AgentRuntime
    from lm_policy import LanguagePolicy
    from native_tool_calls import feedback_input_for, parse
    from schema import fingerprint
    from song_edit_tools import SongEditTools
    from source_audio import audio_hash
    output = args.output_dir
    tasks = json.loads((output / "plan.json").read_text())["tasks"][args.shard_index::args.shard_count]
    evidence = json.loads((BASE / "candidates/objective_results.json").read_text())["rows"]
    policies = {}

    class ReplayPolicy:
        """Apply declared observation ablations only to the model input."""
        def __init__(self, model, variant):
            self.model = model
            self.variant = variant
            self.metadata = {**model.metadata, "variant": variant, "scope": "cached_decision_replay"}

        def decision_input(self, state, tools):
            result = feedback_input_for(state, tools)
            if self.variant in {"guard_no_history", "guard_no_scores"}:
                payload = json.loads(result["messages"][-1]["content"])
                if self.variant == "guard_no_history":
                    payload["task_state"]["history"] = []
                else:
                    payload["task_state"]["objective_reports"] = {key: {"job_id": key,
                        "measurement_available": True, "scores_hidden_for_ablation": True}
                        for key in payload["task_state"].get("objective_reports", {})}
                result["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False)
            return result

        def decide(self, state, tools):
            inputs = self.decision_input(state, tools)
            raw = self.model.generate_text(inputs["messages"], inputs["chat_template_tools"])
            return parse(raw, tools), raw

    for task in tasks:
        directory = output / "sessions" / task["task_id"]
        if (directory / "state.json").exists():
            raise FileExistsError("Existing replay state; no silent resume")
        variant = task["variant"]
        model_key = variant if variant in {"base", "planning", "rank"} else "guard"
        if model_key not in policies:
            adapter = {"base": None, "planning": HERE / "training/stage1_automated_v1",
                "rank": HERE / "training/stage2_official_rank_v2", "guard": HERE / "training/stage2_official_guard_v2"}[model_key]
            if model_key == "guard" and args.guard_adapter:
                adapter = args.guard_adapter
            policies[model_key] = LanguagePolicy(adapter=adapter, device="cuda:0")
        candidates = [r for r in evidence if r["song"] == task["song"] and r["genre"] == task["genre"]]
        if len(candidates) != 4:
            raise ValueError("Need four complete real candidates")
        first = next(r for r in candidates if r["arm"] == "A")
        by_profile = {r["execution_profile"]: r for r in candidates}
        source = json.loads(Path(first["source_report"]).read_text())
        def version(row):
            return {"path": row["wav"], "sha256": audio_hash(row["wav"]), "profile": row["execution_profile"],
                    "caption": row["caption"], "seed": row["seed"]}
        state = {"song_id": first["song"], "user_text": first["user_text"], "source_path": first["source"],
            "source_sha256": first["source_sha256"], "source_analysis": source,
            "current_plan": first["source_relative_plan"], "requirements": first["requirements"],
            "requirements_sha256": fingerprint(first["requirements"]), "audio_versions": {first["job_id"]: version(first)},
            "objective_reports": {}, "evaluation_reports": {}, "generations_used": 1,
            "max_generations": task["budget"], "max_decisions": 10, "history": [], "observations": [],
            "evaluation_preference": "objective_only", "execution_backend": "official", "replay_task": task,
            "scope": "cached_real_candidate_decision_replay"}
        tools = SongEditTools({}, directory, None, generation_gpu=0, execution_backend="official")
        definitions = [t for t in tools.definitions() if t["name"] in {"generate_edit", "measure_objective", "compare_versions"}]
        def generate(arguments, current):
            row = by_profile[arguments["profile"]]
            current["audio_versions"][row["job_id"]] = version(row)
            return {"audio_id": row["job_id"], "cached_generation": True, "actual_nfe": row["actual_nfe"]}
        def measure(arguments, current):
            audio_id = arguments["audio_id"]
            if audio_id not in current["audio_versions"]:
                raise ValueError("Cannot inspect unobserved candidate")
            row = next(r for r in candidates if r["job_id"] == audio_id)
            report = {key: row[key] for key in ["job_id", "coverage", "word_error_rate", "insertions", "deletions",
                                               "substitutions", "genre_gain", "genre_margin", "chroma_similarity"]}
            current["objective_reports"][audio_id] = report
            return {"audio_id": audio_id, "cached_measurement": True, "report": report}
        callbacks = {"generate_edit": generate, "measure_objective": measure, "compare_versions": tools.compare_versions}
        runtime = AgentRuntime(ReplayPolicy(policies[model_key], variant), state, definitions, callbacks,
                               state_path=directory / "state.json")
        runtime.run()
        print(task["task_id"], runtime.state["status"], runtime.state["generations_used"], flush=True)
        # Retain at most one base model on a shard, so unrelated tasks keep VRAM.
        if len(policies) > 1:
            previous = next(key for key in policies if key != model_key)
            del policies[previous]
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=BASE / "replay")
    parser.add_argument("--guard-adapter", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        run(args)
