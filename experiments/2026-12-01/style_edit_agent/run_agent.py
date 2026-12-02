"""Run the model-selected song editing loop; validate inputs without GPU by default."""

import argparse
import json
from pathlib import Path

from agent_runtime import AgentRuntime
from executor import ROOT
from source_audio import audio_hash, inspect_file, report_fingerprint, validate_source_report
from song_edit_tools import SongEditTools


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--song", default="Time")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--lm-device", default="cpu")
    parser.add_argument("--audio-device", default="cpu")
    parser.add_argument("--asr-device", default="cpu")
    parser.add_argument("--audio-model", type=Path)
    parser.add_argument("--source-analysis", type=Path, help="Reuse a verified real-audio report")
    parser.add_argument("--source-analysis-mode", choices=["caption", "attributes"], default="caption")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--planning-adapter", type=Path)
    parser.add_argument("--tool-format", choices=["native", "json"], default="native")
    parser.add_argument("--generation-gpu", type=int)
    parser.add_argument("--max-decisions", type=int, default=12)
    parser.add_argument("--max-generations", type=int, default=3)
    parser.add_argument("--objective-only", action="store_true")
    parser.add_argument("--execution-backend", choices=["legacy", "official"], default="legacy")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_generations <= 3 or not 1 <= args.max_decisions <= 30:
        raise ValueError("Invalid first-version budget")
    if args.generation_gpu is not None and args.generation_gpu < 0:
        raise ValueError("GPU index must be nonnegative")
    records = json.loads((ROOT / "ACE-Step-1.5/experiments/data/covers80_dynamic/manifest_asr.json").read_text())["pairs"]
    record = next((row for row in records if row["song"] == args.song), None)
    if record is None:
        raise ValueError("Song not found in existing manifest")
    source = (ROOT / "ACE-Step-1.5" / record["version_a"]).resolve(strict=True)
    metadata = inspect_file(source)
    state = {"song_id": args.song, "user_text": args.text, "source_path": str(source),
             "source_sha256": audio_hash(source), "seed": args.seed,
             "source_metadata": {"duration_seconds": metadata["duration_seconds"],
                                 "sample_rate": metadata["sample_rate"]},
             "max_decisions": args.max_decisions, "max_generations": args.max_generations,
             "audio_versions": {}, "evaluation_reports": {}}
    state["execution_backend"] = args.execution_backend
    if args.objective_only:
        state["evaluation_preference"] = "objective_only; use measure_objective to compare real versions; return partial if requirements remain unverified"
    if args.source_analysis:
        source_analysis = json.loads(args.source_analysis.read_text())
        validate_source_report(source_analysis, source, require_understanding=True)
        state["source_analysis_sha256"] = report_fingerprint(source_analysis)
        state["source_analysis"] = {key: value for key, value in source_analysis.items()
                                    if key != "model_response"}
    tools = SongEditTools(record, args.session.resolve(), None, args.generation_gpu, args.asr_device,
                         args.source_analysis_mode, args.execution_backend)
    if not args.run:
        print(json.dumps({"mode": "input_validation_only", "source": str(source),
                          "tools": tools.definitions(), "state": state,
                          "audio_generation": False}, ensure_ascii=False, indent=2))
        return
    state_path = args.session / "state.json"
    if state_path.exists():
        raise FileExistsError("Use a new session; automatic restart requires explicit resume semantics")
    from audio_understanding import AudioUnderstanding
    from lm_policy import LanguagePolicy
    # With a cached source and generation disabled there are no candidates to inspect.
    # Reuse the exact report without loading an unused second model.
    audio = (None if args.source_analysis and (args.generation_gpu is None or args.objective_only) else
             AudioUnderstanding(args.audio_model, args.audio_device))
    policy = LanguagePolicy(adapter=args.adapter, device=args.lm_device, tool_format=args.tool_format,
                            planning_adapter=args.planning_adapter)
    tools.audio_model = audio
    runtime = AgentRuntime(policy, state, tools.definitions(), tools.callbacks(), state_path=state_path)
    runtime.save()
    runtime.run()
    print(json.dumps({"session": str(args.session), "status": runtime.state["status"],
                      "generations": runtime.state["generations_used"],
                      "decisions": runtime.state["decisions_used"],
                      "complete_success": runtime.state["complete_success"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
