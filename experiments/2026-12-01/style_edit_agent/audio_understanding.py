"""Read real audio with the pinned Omni Thinker; retain uncalibrated judgements."""

import argparse
import json
from pathlib import Path
import time

from source_audio import FEATURES, audio_hash, inspect_file, validate_source_report
from feedback import validate_report
from schema import fingerprint

HERE = Path(__file__).resolve().parent
AUDIO_FEATURES = ("style", "instruments", "rhythm", "vocals", "arrangement")
SOURCE_PROMPT = """Listen to the audio. Return exactly one JSON object in this shape:
{"features":{"style":{"status":"uncertain","value":null,"evidence":"audible basis"},
"instruments":{"status":"observed","value":"short English description","evidence":"audible basis"},
"rhythm":{"status":"observed","value":"short English description","evidence":"audible basis"},
"vocals":{"status":"observed","value":"short English description","evidence":"audible basis"},
"arrangement":{"status":"observed","value":"short English description","evidence":"audible basis"}}}
Replace the placeholders with actual audible observations. status may be observed, uncertain,
or not_analyzed. For not_analyzed use null value and null evidence. Do not assume the artist,
requested genre, or exact instruments. Do not continue the conversation after the JSON."""
SYSTEM = "You analyze actual music audio and distinguish audible observations from uncertainty."


class AudioUnderstanding:
    def __init__(self, model_path=None, device="cpu", max_new_tokens=700):
        import torch
        from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        path = Path(model_path or HERE / "models/Qwen2.5-Omni-3B")
        verified = path / "download_verified.json"
        if not verified.is_file():
            raise ValueError("Audio model download is not fully verified")
        self.model_info = json.loads(verified.read_text())
        torch.set_num_threads(4)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(path, local_files_only=True)
        config = Qwen2_5OmniConfig.from_pretrained(path, local_files_only=True).thinker_config
        # The supported thinker prefix loads audio understanding without speech-output modules.
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            path, config=config, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.max_new_tokens = max_new_tokens

    def request(self, paths, prompt, expect_json=True):
        import numpy as np
        import soundfile as sf
        import torch
        from scipy.signal import resample_poly
        from math import gcd
        rate = self.processor.feature_extractor.sampling_rate
        audios = []
        for path in paths:
            samples, sr = sf.read(path, dtype="float32", always_2d=True)
            mono = samples.mean(axis=1)
            if not len(mono) or not np.isfinite(mono).all():
                raise ValueError("Empty or nonfinite audio")
            if sr != rate:
                divisor = gcd(sr, rate)
                mono = resample_poly(mono, rate // divisor, sr // divisor)
            audios.append(mono.astype("float32"))
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [
                *({"type": "audio", "audio": str(Path(path).resolve())} for path in paths),
                {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        if audios:
            inputs = self.processor(text=text, audio=audios, sampling_rate=rate,
                                    return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=text, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        started = time.monotonic()
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                     eos_token_id=self.processor.tokenizer.eos_token_id,
                                     pad_token_id=self.processor.tokenizer.eos_token_id)
        raw = self.processor.tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True).strip()
        candidate = raw
        if candidate.startswith("```json") and candidate.endswith("```"):
            candidate = candidate[7:-3].strip()
        elif candidate.startswith("```") and candidate.endswith("```"):
            candidate = candidate[3:-3].strip()
        record = {"raw_output": raw, "duration_seconds": time.monotonic() - started,
                  "audio_paths": [str(Path(p).resolve()) for p in paths],
                  "audio_sha256": [audio_hash(p) for p in paths],
                  "prompt": prompt, "model_id": self.model_info["model_id"],
                  "model_revision": self.model_info["revision"], "device": self.device,
                  "expected_format": "json" if expect_json else "text"}
        if expect_json:
            try:
                record["parsed"] = json.loads(candidate)
            except ValueError as error:
                record["parse_error"] = str(error)
        self.last_response = record
        return record

    def analyze(self, path):
        result = self.request([path], SOURCE_PROMPT)
        report = inspect_file(path)
        parsed = result.get("parsed", {})
        features = parsed.get("features", {})
        if set(features) != set(AUDIO_FEATURES):
            raise ValueError("Audio model returned an incomplete observation; inspect raw output")
        for key in AUDIO_FEATURES:
            feature = features[key]
            evidence = feature.get("evidence")
            if isinstance(evidence, str) and evidence.strip().lower() in {"audible basis", "short english description"}:
                raise ValueError("Audio model copied a prompt placeholder instead of giving evidence")
            report["features"][key] = {
                "status": feature["status"], "value": feature["value"],
                "evidence": ({"audible_basis": feature["evidence"], "audio_sha256": report["source_sha256"],
                              "model_revision": self.model_info["revision"],
                              "calibration_status": "uncalibrated"} if feature["evidence"] else None)}
        report["analysis_status"] = "audio_understanding_report"
        report["analyzer"] = {"name": self.model_info["model_id"], "method": "audio_model",
                              "audio_input_used": True, "revision": self.model_info["revision"],
                              "calibration_status": "uncalibrated"}
        report["model_response"] = result
        return validate_source_report(report, path, require_understanding=True)

    def describe(self, path):
        """Start with an actual brief caption; leave individual attributes unanalyzed."""
        result = self.request([path], "Describe what you hear in this music clip in 2-3 sentences. "
            "Focus on the audible accompaniment, vocal presence, tempo and musical texture. "
            "Do not name the song or artist. State uncertainty instead of guessing. No JSON.",
            expect_json=False)
        raw = result["raw_output"]
        if not raw or raw.startswith("{"):
            raise ValueError("Expected a real-audio description")
        report = inspect_file(path)
        report["analysis_status"] = "audio_understanding_report"
        report["analyzer"] = {"name": self.model_info["model_id"], "method": "audio_model",
            "audio_input_used": True, "revision": self.model_info["revision"],
            "calibration_status": "uncalibrated", "scope": "coarse_music_description"}
        report["features"]["arrangement"] = {"status": "observed", "value": raw,
            "evidence": {"raw_audio_description": raw, "audio_sha256": report["source_sha256"],
                         "model_revision": self.model_info["revision"],
                         "calibration_status": "uncalibrated"}}
        report["model_response"] = result
        return validate_source_report(report, path, require_understanding=True)

    def inspect(self, source, audio, requirements):
        check_ids = ["target_style"] + list(requirements["preserve"])
        for field in ("style_attributes", "instrument_preferences", "rhythm_preferences", "avoid"):
            check_ids.extend(f"{field}:{i}" for i in range(len(requirements[field])))
        prompt = ("Audio 1 is the original song, audio 2 is the candidate edit. Listen to both. "
                  "Assess the following fixed requirements; be cautious about lyric and melody identity. "
                  "Return only JSON with checks, one entry per ID: id, judgement "
                  "(satisfied, unsatisfied, insufficient_evidence), and audible_basis. "
                  "Do not assume that the requested edit actually happened. Requirements: "
                  + json.dumps(requirements, ensure_ascii=False)
                  + " Required IDs: " + json.dumps(check_ids))
        response = self.request([source, audio], prompt)
        proposals = response.get("parsed", {}).get("checks", [])
        by_id = {entry["id"]: entry for entry in proposals}
        if set(by_id) != set(check_ids) or len(by_id) != len(proposals):
            raise ValueError("Audio critic skipped or duplicated a requirement")
        checks = []
        for key in check_ids:
            entry = by_id[key]
            if entry["judgement"] not in {"satisfied", "unsatisfied", "insufficient_evidence"}:
                raise ValueError("Invalid audio judgement")
            checks.append({"id": key, "status": "insufficient_evidence",
                "evidence": {"model_judgement": entry["judgement"],
                             "audible_basis": entry["audible_basis"],
                             "source_sha256": audio_hash(source), "audio_sha256": audio_hash(audio),
                             "model_revision": self.model_info["revision"],
                             "calibration_status": "uncalibrated"}})
        report = {"audio_path": str(Path(audio).resolve()), "audio_sha256": audio_hash(audio),
                  "requirements_sha256": fingerprint(requirements), "checks": checks,
                  "model_response": response, "calibration_status": "uncalibrated"}
        return validate_report(requirements, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=["caption", "attributes"], default="caption")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new report path")
    if bool(args.source) != bool(args.requirements):
        raise ValueError("Candidate inspection needs both source and requirements")
    analyzer = AudioUnderstanding(args.model, args.device)
    report = (analyzer.inspect(args.source, args.audio, json.loads(args.requirements.read_text()))
              if args.source else (analyzer.describe(args.audio) if args.mode == "caption" else analyzer.analyze(args.audio)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "analysis": report.get("analysis_status", "candidate_inspection"),
                      "calibration_status": "uncalibrated"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
