"""Prepare and run matched text versus whole-recording audio development arms.

Reuse official ACE generation, paired preprocessing, Omni audio understanding,
MERT feature extraction, four-rank training, and existing objective scoring.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"
BASE = HERE / "style_module_v2/text_audio_pilot"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare():
    old = json.loads((HERE / "style_module_v1/pilot_v2/plan.json").read_text())
    rows = []
    for original in old["rows"]:
        target_version = "b" if original["direction"] == "a_to_b" else "a"
        start = original[f"start_{target_version}"]
        duration = original["original_duration_b"] if target_version == "b" else 20.0
        row = {**original, "target_version": target_version,
               "reference_original": str(ACE / original[f"source_{target_version}"]),
               "excluded_seconds": [[max(0, start - 1), start + duration + 1]],
               "tensor": str(BASE / "cache" / (original["item_id"] + ".pt")),
               "music_features": str(BASE / "music_features" / (original["item_id"] + ".pt")),
               "reference": str(BASE / "references" / (original["item_id"] + ".wav")),
               "description": str(BASE / "descriptions" / (original["item_id"] + ".json"))}
        # Previous captions have incomplete direction mappings and clip-only scope.
        row.pop("caption", None)
        rows.append(row)
    plan = {"protocol": "matched_text_audio_reference_development_v1", "rows": rows,
            "training_songs": sorted({r["song"] for r in rows if r["split"] == "train"}),
            "validation_songs": old["validation_songs"], "independent_songs": 7,
            "evaluation_scope": "five_training_two_validation_songs_not_final_test",
            "same_recording_reference": True, "target_interval_excluded": True,
            "human_verified": 0, "source_plan_sha256": digest(HERE / "style_module_v1/pilot_v2/plan.json"),
            "priority_arms": ["A", "B", "C", "D"], "optional_arm_E": "deferred_complementarity",
            "steps_per_trainable_arm": 64, "requested_decoder_steps": 8,
            "arm_descriptions": {"A": "简短曲风文字＋官方ACE", "B": "详细曲风文字＋官方ACE",
                "C": "详细文字＋训练文字适配器", "D": "整首参考音乐＋训练音频适配器"}}
    encoded = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    path = BASE / "plan.json"
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError("Frozen development plan changed")
    for name in ["logs", "references", "descriptions", "music_features", "cache"]:
        (BASE / name).mkdir(parents=True, exist_ok=True)
    path.write_text(encoded)
    print(json.dumps({"prepared_directions": len(rows), "train_songs": 5,
                      "validation_songs": 2, "E": "deferred"}), flush=True)


def initialize_environment(gpu):
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(snapshot / "checkpoints")
    sys.path.insert(0, str(ACE / "experiments"))
    sys.path.insert(0, str(snapshot))
    return snapshot


def selected(args):
    return json.loads((BASE / "plan.json").read_text())["rows"][args.shard_index::args.shard_count]


def describe(args):
    """Cover every eligible second with 20-second audio captions, then summarize.

    Descriptions are automatic, uncalibrated evidence, not verified genre labels.
    The same reference waveform is used for text descriptions and MERT features.
    """
    initialize_environment(args.gpu)
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from audio_understanding import AudioUnderstanding
    from music_style_condition import recording_windows
    torch.set_num_threads(2)
    rows = selected(args)
    if not rows:
        return
    analyzer = AudioUnderstanding(device="cuda:0", max_new_tokens=260)
    for row in rows:
        final = Path(row["description"])
        if final.exists():
            record = json.loads(final.read_text())
            if record["original_audio_sha256"] != digest(row["reference_original"]):
                raise RuntimeError("Reference recording changed")
            continue
        waveform, rate = librosa.load(row["reference_original"], sr=24000, mono=True)
        windows = recording_windows(len(waveform), rate, seconds=20,
                                    excluded=row["excluded_seconds"])
        directory = BASE / "caption_segments" / row["item_id"]
        directory.mkdir(parents=True, exist_ok=True)
        reports, segments = [], []
        for index, (left, right) in enumerate(windows):
            clip = directory / f"segment_{index:03d}.wav"
            report_path = clip.with_suffix(".json")
            if not clip.exists():
                sf.write(clip, waveform[left:right], rate)
            if report_path.exists():
                report = json.loads(report_path.read_text())
                if report["audio_sha256"] != [digest(clip)]:
                    raise RuntimeError("Cached description refers to changed audio")
            else:
                report = analyzer.request([clip],
                    "Describe this music segment in English. State the audible instruments, "
                    "rhythmic feel, vocal delivery, energy and arrangement texture. "
                    "Use at most 65 words. Do not transcribe lyrics or identify the song or artist. "
                    "Do not guess inaudible instruments or exact tempo; mention uncertainty.", expect_json=False)
                save_json(report_path, report)
            reports.append(report)
            segments.append(waveform[left:right])
            print(row["item_id"], "caption_segment", index + 1, "/", len(windows), flush=True)
        reference = Path(row["reference"])
        if not reference.exists():
            sf.write(reference, np.concatenate(segments), rate)
        evidence = "\n".join(f"Segment {i + 1}: {r['raw_output']}" for i, r in enumerate(reports))
        summary = analyzer.request([], "These are audio observations covering a reference recording. "
            "Combine repeated observations and retain musical differences between sections. "
            "Return exactly JSON with two keys: short_caption (10-18 English words) and "
            "detailed_caption (70-120 English words). Describe musical style, instrumentation, "
            "rhythmic feel, delivery and arrangement only when supported by the observations. "
            "No artist/song identity, no lyrics, no invented musical facts. Preserve uncertainty.\n" + evidence)
        captions = summary.get("parsed")
        if not isinstance(captions, dict) or any(not isinstance(captions.get(k), str)
                or not captions[k].strip() for k in ["short_caption", "detailed_caption"]):
            save_json(final.with_suffix(".failed.json"), summary)
            raise ValueError("Caption summarizer returned no usable short/detailed captions")
        record = {"item_id": row["item_id"], **captions, "segments": len(windows),
                  "recording_seconds": len(waveform) / rate,
                  "processed_seconds": sum(r - l for l, r in windows) / rate,
                  "excluded_seconds": row["excluded_seconds"],
                  "original_audio_sha256": digest(row["reference_original"]),
                  "reference_audio_sha256": digest(reference),
                  "analyzer": {"model": analyzer.model_info["model_id"],
                               "revision": analyzer.model_info["revision"],
                               "human_verified": False, "calibration_status": "uncalibrated"},
                  "summary_response": summary, "window_reports": [str(directory / f"segment_{i:03d}.json")
                                  for i in range(len(windows))]}
        save_json(final, record)
        print(row["item_id"], "caption_complete", flush=True)


def features(args):
    initialize_environment(args.gpu)
    import torch
    from music_style_condition import encode_recording
    torch.set_num_threads(2)
    for row in selected(args):
        path = Path(row["music_features"])
        if path.exists():
            metadata = json.loads(path.with_suffix(".json").read_text())
            if metadata["output_sha256"] != digest(path) or metadata["audio_sha256"] != digest(row["reference_original"]):
                raise RuntimeError("Music feature cache changed")
            continue
        encode_recording(row["reference_original"], HERE / "style_module_v2/models/MERT-v1-95M",
                         path, device="cuda:0", excluded=row["excluded_seconds"])


def cache(args):
    """Cache neutral ACE conditions and detailed text features for both adapters."""
    snapshot = initialize_environment(args.gpu)
    import torch
    from acestep.handler import AceStepHandler
    from paired_allocator_setup import prepare_pair_inputs
    torch.set_num_threads(2)
    rows = selected(args)
    if not rows:
        return
    handler = AceStepHandler()
    status, ok = handler.initialize_service(project_root=str(snapshot), config_path="acestep-v15-turbo",
        device="cuda", use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.eval().requires_grad_(False)
    for row in rows:
        path = Path(row["tensor"])
        if path.exists():
            metadata = json.loads(path.with_suffix(".json").read_text())
            if metadata["sha256"] != digest(path):
                raise RuntimeError("Neutral ACE cache changed")
            continue
        description = json.loads(Path(row["description"]).read_text())
        with torch.no_grad(), patch.object(handler, "process_reference_audio",
                return_value=torch.zeros(2, 30 * handler.sample_rate)):
            pair = prepare_pair_inputs(handler, source=Path(row["source"]), target=Path(row["target"]),
                                       lyrics=row["lyrics"], caption="")
            tokenized = handler.text_tokenizer(description["detailed_caption"],
                return_tensors="pt", truncation=False)
            ids = tokenized.input_ids.to(handler.device)
            with handler._load_model_context("text_encoder"):
                text_features = handler.infer_text_embeddings(ids)
        if ids.shape[1] > 220:
            raise ValueError("Detailed text exceeds the explicitly shared text budget")
        pair["detailed_text_features"] = text_features.detach()
        pair["music_segment_features"] = torch.load(row["music_features"], weights_only=True,
                map_location="cpu")["segment_features"].unsqueeze(0)
        torch.save({k: v.cpu().contiguous() for k, v in pair.items()}, path)
        save_json(path.with_suffix(".json"), {"item_id": row["item_id"], "sha256": digest(path),
            "caption": "", "detailed_caption": description["detailed_caption"],
            "source_sha256": digest(row["source"]), "target_sha256": digest(row["target"]),
            "shapes": {k: list(v.shape) for k, v in pair.items()}})
        print(row["item_id"], "neutral_and_text_cache_complete", flush=True)


def generation_plan():
    plan = json.loads((BASE / "plan.json").read_text())
    rows = []
    for item in (r for r in plan["rows"] if r["split"] == "validation"):
        description = json.loads(Path(item["description"]).read_text())
        for arm in "ABCD":
            for seed in (20261201, 20261202):
                row = {"song": item["song"] + ":" + item["direction"], "original_song": item["song"],
                    "direction": item["direction"], "arm": arm, "seed": seed, "source": item["source"],
                    "lyrics": item["lyrics"], "caption": description["short_caption"] if arm == "A" else
                        description["detailed_caption"] if arm == "B" else "",
                    "vocal_language": "en", "asr_language": "English", "genre": "reference_condition",
                    "request_id": "reference_style", "duration_requested": 20, "steps": 8, "shift": 1.,
                    "dcw_enabled": None, "audio_cover_strength": .8, "cover_noise_strength": 0.,
                    "reference_audio": None, "target_style_reference": item["reference"],
                    "target_audio": item["target"], "reference_tensor": item["tensor"],
                    "adapter_mode": {"A": None, "B": None, "C": "text_adapter", "D": "music_adapter"}[arm],
                    "requirements": {k: [] for k in ["style_attributes", "instrument_preferences", "rhythm_preferences", "avoid"]},
                    "human_verified": False, "purpose": "development_only_matched_text_audio_pilot"}
                row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
                rows.append(row)
    output = BASE / "generation"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    save_json(output / "plan.json", {"protocol": plan["protocol"], "rows": rows,
        "snapshot": str(HERE / "official_baseline_v1/official_snapshot"),
        "commit": "ca1e85fe9430179831e6bc6be790c332190a3866", "arm_descriptions": plan["arm_descriptions"],
        "training_songs": plan["training_songs"], "validation_songs": plan["validation_songs"],
        "checkpoint_selection": "fixed_64_steps_final", "optional_E": "deferred"})
    print("prepared", len(rows), "generation_jobs", flush=True)


def generate(args):
    output = args.output_dir or BASE / "generation"
    plan = json.loads((output / "plan.json").read_text())
    if args.merge:
        results = [json.loads((output / "jobs" / r["job_id"] / "result.json").read_text()) for r in plan["rows"]]
        save_json(output / "generation.json", {**plan, "rows": results})
        return
    snapshot = initialize_environment(args.gpu)
    import torch
    from acestep.handler import AceStepHandler
    from music_style_condition import MusicStyleConditioner, TextStyleConditioner, FrozenMertConditioner, music_style_encoder_hook
    from run_official_baseline import generate as official_generate
    torch.set_num_threads(2)
    handler = AceStepHandler()
    status, ok = handler.initialize_service(project_root=str(snapshot), config_path="acestep-v15-turbo",
        device="cuda", use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.eval().requires_grad_(False)
    adapters = {}
    scheduled = ([r for r in plan["rows"] if r["generation_shard"] == args.shard_index]
                 if plan.get("grouped_generation_shards") else plan["rows"][args.shard_index::args.shard_count])
    for row in scheduled:
        mode = row["adapter_mode"]
        path = (Path(row["style_checkpoint"]) if row.get("style_checkpoint") else
                BASE / "training" / mode / "final/style_encoder.pt") if mode else None
        adapter_key = str(path) if mode else None
        if mode and adapter_key not in adapters:
            state = torch.load(path, weights_only=True, map_location="cpu")
            cls = FrozenMertConditioner if mode == "music_frozen" else TextStyleConditioner if mode == "text_adapter" else MusicStyleConditioner
            module = cls(**state["config"]).to(handler.device).eval()
            module.load_state_dict(state["state_dict"])
            adapters[adapter_key] = module
        original_decoder = handler.model.decoder
        if row.get("generator_lora"):
            from peft import PeftModel
            handler.model.decoder = PeftModel.from_pretrained(original_decoder, row["generator_lora"]).eval()
        try:
            with torch.no_grad():
                if mode:
                    pair = torch.load(row["reference_tensor"], weights_only=True, map_location="cpu")
                    features = pair["detailed_text_features"] if mode == "text_adapter" else pair["music_segment_features"]
                    with music_style_encoder_hook(handler.model, adapters[adapter_key], features, neutral_caption=""):
                        saved = official_generate(handler, row, output, plan["commit"])
                else:
                    saved = official_generate(handler, row, output, plan["commit"])
        finally:
            if row.get("generator_lora"):
                handler.model.decoder = handler.model.decoder.unload()
        saved["comparison_runner_sha256"] = digest(Path(__file__))
        if mode:
            saved["adapter_checkpoint_sha256"] = digest(path)
        if row.get("generator_lora"):
            saved["generator_lora_sha256"] = {p.name: digest(p) for p in Path(row["generator_lora"]).iterdir() if p.is_file()}
        save_json(output / "jobs" / row["job_id"] / "result.json", saved)
        print(row["song"], row["arm"], row["seed"], "generated", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "describe", "features", "cache", "generation-plan", "generate"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    {"prepare": prepare, "generation-plan": generation_plan}.get(args.stage, lambda: {
        "describe": describe, "features": features, "cache": cache, "generate": generate}[args.stage](args))()


if __name__ == "__main__":
    main()
