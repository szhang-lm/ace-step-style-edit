"""Register existing audio, planning, generation and inspection implementations."""

import copy
import json
from pathlib import Path
import time
import subprocess

from executor import PROFILES, RUNNER_DIR, make_row
from planning import PLAN_PARAMETERS, validate_plan
from schema import fingerprint
from source_audio import audio_hash, report_fingerprint, validate_source_report


class SongEditTools:
    def __init__(self, song_record, session, audio_model, generation_gpu=None, asr_device="cpu", source_analysis_mode="caption", execution_backend="legacy"):
        self.song_record = song_record
        self.session = Path(session)
        self.audio_model = audio_model
        self.generation_gpu = generation_gpu
        self.asr_device = asr_device
        if execution_backend not in {"legacy", "official"}:
            raise ValueError("Unsupported execution backend")
        self.execution_backend = execution_backend
        if source_analysis_mode not in {"caption", "attributes"}:
            raise ValueError("Unsupported source analysis mode")
        self.source_analysis_mode = source_analysis_mode

    def definitions(self):
        tools = [
            {"name": "analyze_source", "description": "Read the real original audio. Return a coarse music description in caption mode or per-feature observations in attributes mode. Unknown attributes remain unknown; uncalibrated descriptions need verification.",
             "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
            {"name": "plan_edit", "description": "Submit requirements, source-relative change_plan and generator_input.caption. Read source analysis first. Later plans must keep all original acceptance requirements.",
             "parameters": copy.deepcopy(PLAN_PARAMETERS)},
            {"name": "inspect_audio", "description": "Listen to original and an actual candidate; return per-requirement findings and uncertainty. Uncalibrated judgements cannot establish success.",
             "parameters": {"type": "object", "required": ["audio_id"], "additionalProperties": False,
                            "properties": {"audio_id": {"type": "string", "description": "existing generated version ID"}}}},
            {"name": "transcribe_audio", "description": "Run independent unprompted ASR on source or a candidate to check sung content. Historical lyrics and singing ASR remain unreviewed.",
             "parameters": {"type": "object", "required": ["audio_id"], "additionalProperties": False,
                            "properties": {"audio_id": {"type": "string", "description": "source or an existing generated ID"}}}},
            {"name": "measure_objective", "description": "Measure an actual candidate using independent ASR, CLAP target style gain, and chroma. User currently wants objective comparisons without subjective review. Scores support revision and partial results; they do not certify all requirements.",
             "parameters": {"type": "object", "required": ["audio_id"], "additionalProperties": False,
                            "properties": {"audio_id": {"type": "string", "description": "existing generated version ID"}}}},
            {"name": "compare_versions", "description": "Read actual reports for candidate versions, supporting comparison, further checks, rollback or finish. Does not generate new audio.",
             "parameters": {"type": "object", "required": ["audio_ids"], "additionalProperties": False,
                            "properties": {"audio_ids": {"type": "array", "minItems": 2, "uniqueItems": True,
                                                          "items": {"type": "string"}}}}},
        ]
        if self.generation_gpu is not None:
            tools.append({"name": "generate_edit", "description": "Execute the accepted caption with ACE from the original source, at most three times. source_weak/medium/strong start at pure noise with 4/6/8 source-conditioned steps. original_start_17pct/36pct/50pct initialize the diffusion latent with 16.7%/35.7%/50% original latent and use 5/3/2 steps, all source conditioned. Stronger original initialization improved measured lyrics but reduced style gain in development data; select using actual feedback. These are latent interpolation coefficients, not waveform mixing ratios.",
                          "parameters": {"type": "object", "required": ["profile"], "additionalProperties": False,
                                         "properties": {"profile": {"enum": list(PROFILES)}}}})
        if self.execution_backend == "official":
            for tool in tools:
                if tool["name"] == "generate_edit":
                    tool["description"] = (
                        "Execute the accepted caption with pinned official ACE API defaults: "
                        "8 requested steps, shift=1, default DCW, no original-audio timbre reference. "
                        "source_weak/medium/strong use pure-noise initialization and source-conditioning "
                        "strength 0.5/0.8/1.0. original_start profiles use cover_noise_strength "
                        "0.2/0.4/0.6. These are scheduling settings, not waveform mixing or the "
                        "legacy latent percentages; actual evaluations are traced per output. "
                        "Choose using measured lyrics and style feedback; no promised improvement.")
        return tools

    def callbacks(self):
        names = [tool["name"] for tool in self.definitions()]
        return {name: self.wrap(getattr(self, name)) for name in names}

    def wrap(self, callback):
        def execute(arguments, state):
            source = Path(state["source_path"])
            if audio_hash(source) != state["source_sha256"]:
                raise ValueError("Source audio changed after session creation")
            started = time.monotonic()
            try:
                result = callback(arguments, state)
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
                directory = self.session / "tool_errors"
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"{time.time_ns()}.json"
                failure = {"tool": callback.__name__, "arguments": arguments,
                           "error": str(error), "duration_seconds": time.monotonic() - started}
                if callback.__name__ in {"analyze_source", "inspect_audio"}:
                    failure["audio_model_response"] = getattr(self.audio_model, "last_response", None)
                path.write_text(json.dumps(failure, ensure_ascii=False, indent=2))
                raise RuntimeError(f"{error}; raw tool evidence saved to {path}") from error
            result["duration_seconds"] = time.monotonic() - started
            return result
        return execute

    @staticmethod
    def require_args(arguments, expected):
        if set(arguments) != set(expected):
            raise ValueError("Tool arguments do not match the implemented interface")

    def analyze_source(self, arguments, state):
        self.require_args(arguments, [])
        if state.get("source_analysis"):
            validate_source_report(state["source_analysis"], state["source_path"], require_understanding=True)
            return {"source_analysis": state["source_analysis"], "cached": True}
        analyze = self.audio_model.describe if self.source_analysis_mode == "caption" else self.audio_model.analyze
        report = analyze(state["source_path"])
        validate_source_report(report, state["source_path"], require_understanding=True)
        state["source_analysis"] = report
        state["source_analysis_sha256"] = report_fingerprint(report)
        directory = self.session / "source_reports"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (state["source_analysis_sha256"] + ".json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        # Keep raw model response in the evidence file, not every repeated prompt.
        summary = {key: value for key, value in report.items() if key != "model_response"}
        state["source_analysis"] = summary
        state["source_analysis_summary_sha256"] = report_fingerprint(summary)
        return {"source_analysis": summary, "report_path": str(path)}

    def plan_edit(self, arguments, state):
        self.require_args(arguments, ["plan"])
        if "source_analysis" not in state:
            raise ValueError("Need real source audio observations before planning")
        plan = validate_plan(arguments["plan"], state["source_analysis"])
        requirements = plan["requirements"]
        if state.get("requirements") and fingerprint(state["requirements"]) != fingerprint(requirements):
            raise ValueError("Revised plan changed fixed acceptance requirements")
        state["requirements"] = copy.deepcopy(requirements)
        state["requirements_sha256"] = fingerprint(requirements)
        state["current_plan"] = copy.deepcopy(plan)
        return {"plan": plan, "can_generate": requirements["action"] == "edit"}

    def generate_edit(self, arguments, state):
        self.require_args(arguments, ["profile"])
        if self.generation_gpu is None:
            raise ValueError("No generation device enabled")
        plan = state.get("current_plan")
        if plan is None or plan["requirements"]["action"] != "edit":
            raise ValueError("Need an executable reviewed-format plan")
        profile = arguments["profile"]
        if profile not in PROFILES:
            raise ValueError("Unsupported source-conditioning profile")
        source_report = state["source_analysis"]
        validate_source_report(source_report, state["source_path"], require_understanding=True)
        seed = state["seed"] + state["generations_used"] - 1
        row = make_row(state["requirements"], self.song_record, seed, profile,
                       target_caption=plan["generator_input"]["caption"],
                       execution_backend=self.execution_backend)
        row.update(request_id="agent_task", lyrics_status="historical_asr_not_human_verified",
                   source_analysis_sha256=state["source_analysis_sha256"])
        # The runner changes CUDA_VISIBLE_DEVICES; isolate it from already loaded LM/audio models.
        directory = self.session / "generation"
        directory.mkdir(parents=True, exist_ok=True)
        plan_path = directory / (row["job_id"] + ".plan.json")
        job_output = directory / row["job_id"]
        if self.execution_backend == "official":
            job_output.mkdir(exist_ok=True)
            official_plan = {"rows": [row],
                "commit": "ca1e85fe9430179831e6bc6be790c332190a3866",
                "snapshot": str(Path(__file__).parent / "official_baseline_v1/official_snapshot")}
            (job_output / "plan.json").write_text(json.dumps(official_plan, indent=2))
        plan_path.write_text(json.dumps({"rows": [row]}, ensure_ascii=False, indent=2))
        python = "/cfs/cfs-h80qwxi5/kkszhang/song_gene_and_edit/ACE-Step-1.5/.venv/bin/python"
        log_path = directory / (row["job_id"] + ".log")
        with log_path.open("w") as handle:
            command = ([python, str(Path(__file__).parent / "run_official_baseline.py"),
                "--output-dir", str(job_output), "--gpu", str(self.generation_gpu),
                "--shard-index", "0", "--shard-count", "1"]
                if self.execution_backend == "official" else
                [python, str(RUNNER_DIR / "run_sweep_dual.py"),
                "--plan", str(plan_path), "--output-dir", str(directory / row["job_id"]),
                "--run", "--gpu", str(self.generation_gpu)])
            process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"ACE generation failed; see {log_path}")
        result_path = directory / row["job_id"] / "jobs" / row["job_id"] / "result.json"
        result = json.loads(result_path.read_text())
        audio_id = result["job_id"]
        state.setdefault("audio_versions", {})[audio_id] = {
            "path": str(Path(result["wav"]).resolve()), "sha256": audio_hash(result["wav"]),
            "profile": profile, "caption": row["caption"], "seed": seed,
            "result_path": str(result_path)}
        return {"audio_id": audio_id, **state["audio_versions"][audio_id]}

    def inspect_audio(self, arguments, state):
        self.require_args(arguments, ["audio_id"])
        audio_id = arguments["audio_id"]
        if audio_id not in state.get("audio_versions", {}):
            raise ValueError("Unknown candidate audio")
        version = state["audio_versions"][audio_id]
        if audio_hash(version["path"]) != version["sha256"]:
            raise ValueError("Candidate changed after generation")
        report = self.audio_model.inspect(state["source_path"], version["path"], state["requirements"])
        report["job_id"] = audio_id
        state.setdefault("evaluation_reports", {})[audio_id] = report
        directory = self.session / "evaluation_reports"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (audio_id + ".json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        summary = {key: value for key, value in report.items() if key != "model_response"}
        state["evaluation_reports"][audio_id] = summary
        return {"audio_id": audio_id, "report": summary, "report_path": str(path)}

    def transcribe_audio(self, arguments, state):
        self.require_args(arguments, ["audio_id"])
        audio_id = arguments["audio_id"]
        if audio_id == "source":
            path = state["source_path"]
        else:
            version = state.get("audio_versions", {}).get(audio_id)
            if not version or audio_hash(version["path"]) != version["sha256"]:
                raise ValueError("Unknown or changed ASR candidate")
            path = version["path"]
        directory = self.session / "asr_reports"
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / (audio_hash(path) + ".json")
        if not output.exists():
            script = Path(__file__).parent / "asr_audio.py"
            python = "/cfs/cfs-h80qwxi5/kkszhang/env_qwen3_asr/bin/python"
            command = [python, str(script), "--audio", path, "--reference",
                       self.song_record["transcript_a"], "--language", "English",
                       "--device", self.asr_device, "--output", str(output)]
            with output.with_suffix(".log").open("w") as handle:
                process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"ASR failed; see {output.with_suffix('.log')}")
        report = json.loads(output.read_text())
        if report["audio_sha256"] != audio_hash(path):
            raise ValueError("Cached ASR report does not match the actual audio")
        state.setdefault("asr_reports", {})[audio_id] = report
        return {"audio_id": audio_id, "asr_report": report, "report_path": str(output)}

    def compare_versions(self, arguments, state):
        self.require_args(arguments, ["audio_ids"])
        ids = arguments["audio_ids"]
        if not isinstance(ids, list) or len(set(ids)) != len(ids) or len(ids) < 2:
            raise ValueError("Compare at least two distinct actual versions")
        results = []
        for audio_id in ids:
            version = state.get("audio_versions", {}).get(audio_id)
            if not version or audio_hash(version["path"]) != version["sha256"]:
                raise ValueError("Version missing or changed")
            report = state.get("evaluation_reports", {}).get(audio_id)
            if report is None:
                report = state.get("objective_reports", {}).get(audio_id)
            if report is None:
                raise ValueError("Inspect or objectively measure each version before comparing")
            results.append({"audio_id": audio_id, "version": version, "report": report})
        state["comparison_observed"] = True
        return {"versions": results, "ranking": "agent_must_decide_using_real_evidence"}

    def measure_objective(self, arguments, state):
        self.require_args(arguments, ["audio_id"])
        audio_id = arguments["audio_id"]
        version = state.get("audio_versions", {}).get(audio_id)
        if not version or audio_hash(version["path"]) != version["sha256"]:
            raise ValueError("Unknown or changed objective candidate")
        transcription = self.transcribe_audio(arguments, state)["asr_report"]
        directory = self.session / "objective_reports" / audio_id
        directory.mkdir(parents=True, exist_ok=True)
        result = json.loads(Path(version["result_path"]).read_text())
        result.update(request_id="agent_task", wav=version["path"])
        (directory / "generation.json").write_text(json.dumps({"rows": [result]}, ensure_ascii=False, indent=2))
        score_path = directory / "acoustic_scores.json"
        if not score_path.exists():
            python = "/cfs/cfs-h80qwxi5/kkszhang/song_gene_and_edit/ACE-Step-1.5/.venv/bin/python"
            command = [python, str(Path(__file__).parent / "score_audio.py"),
                       "--output-dir", str(directory), "--device", self.asr_device]
            with (directory / "acoustic.log").open("w") as handle:
                process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"Objective acoustic scoring failed; see {directory / 'acoustic.log'}")
        acoustic = json.loads(score_path.read_text())
        if len(acoustic) != 1 or acoustic[0]["job_id"] != audio_id:
            raise ValueError("Acoustic scores refer to another candidate")
        from objective_results import word_errors
        report = {"audio_id": audio_id, "audio_path": version["path"], "audio_sha256": version["sha256"],
                  "requirements_sha256": state["requirements_sha256"],
                  "coverage": transcription["coverage"], "asr_text": transcription["text"],
                  **word_errors(self.song_record["transcript_a"], transcription["text"]),
                  **acoustic[0], "all_requirements_verified": False,
                  "limits": "Objective proxies only; no human review or precise melody certification."}
        (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        state.setdefault("objective_reports", {})[audio_id] = report
        return {"audio_id": audio_id, "objective_report": report}
