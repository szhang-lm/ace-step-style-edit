"""Run matched official, native-reference and independently trained pilot arms."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v1/pilot_v2"


def prepare():
    """Freeze five arms with identical captions, seeds, requested steps and held-out songs."""
    plan = json.loads((BASE / "plan.json").read_text())
    output = BASE / "generation"
    rows = []
    for item in (r for r in plan["rows"] if r["split"] == "validation"):
        for arm in "ABCDE":
            for seed in (20261201, 20261202):
                row = {"song": item["song"] + ":" + item["direction"], "original_song": item["song"],
                    "direction": item["direction"], "genre": "reference_condition", "request_id": "reference_style",
                    "method": "style_pilot", "arm": arm, "seed": seed, "source": item["source"],
                    "source_sha256": hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest(),
                    "lyrics": item["lyrics"], "caption": item["caption"], "vocal_language": "en",
                    "asr_language": "English", "duration_requested": 20, "steps": 8, "shift": 1.0,
                    "dcw_enabled": None, "audio_cover_strength": 0.8, "cover_noise_strength": 0.0,
                    "reference_audio": item["reference"] if arm == "B" else None,
                    "target_style_reference": item["reference"], "target_audio": item["target"],
                    "reference_tensor": item["tensor"], "adapter_mode": {"A": None, "B": None,
                    "C": "lora", "D": "module", "E": "joint"}[arm], "checkpoint": "final",
                    "style_strength": 1.0 if arm in "DE" else 0.0,
                    "requirements": {k: [] for k in ("style_attributes", "instrument_preferences", "rhythm_preferences", "avoid")},
                    "purpose": "song_holdout_development_pilot_not_final_test", "human_verified": False}
                row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
                rows.append(row)
    output.mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    frozen = {"protocol": "five_arm_style_condition_song_holdout_pilot_v2", "rows": rows,
              "snapshot": str(HERE / "official_baseline_v1/official_snapshot"),
              "commit": "ca1e85fe9430179831e6bc6be790c332190a3866",
              "checkpoint_selection": "fixed_64_step_final_all_arms", "independent_songs": 2,
              "arm_descriptions": {"A": "official_no_reference", "B": "official_native_reference",
                  "C": "independently_trained_LoRA_only", "D": "independently_trained_module_only",
                  "E": "independently_trained_joint"}}
    text = json.dumps(frozen, ensure_ascii=False, indent=2)
    path = output / "plan.json"
    if path.exists() and path.read_text() != text:
        raise FileExistsError("Frozen generation plan changed")
    path.write_text(text)
    print(f"prepared {len(rows)} matched holdout outputs", flush=True)


def run(args):
    """Load one handler per shard and swap only the explicit independent adapters."""
    output = args.output_dir
    plan = json.loads((output / "plan.json").read_text())
    if args.merge:
        rows = [json.loads((output / "jobs" / r["job_id"] / "result.json").read_text()) for r in plan["rows"]]
        (output / "generation.json").write_text(json.dumps({**plan, "rows": rows}, ensure_ascii=False, indent=2))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(Path(plan["snapshot"]) / "checkpoints")
    os.environ["HF_HUB_OFFLINE"] = "1"
    for key in list(os.environ):
        if key.startswith("ACESTEP_VOCAL_") or key == "ACESTEP_DYNAMIC_NOISE_CONTROLLER":
            del os.environ[key]
    sys.path.insert(0, plan["snapshot"])
    import torch
    from peft import PeftModel
    from acestep.handler import AceStepHandler
    from style_condition import StyleConditionEncoder, style_projector_hook
    from run_official_baseline import generate
    torch.set_num_threads(2)
    handler = AceStepHandler()
    status, ok = handler.initialize_service(project_root=plan["snapshot"], config_path="acestep-v15-turbo",
        device="cuda", use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.requires_grad_(False).eval()
    original_decoder = handler.model.decoder
    for row in plan["rows"][args.shard_index::args.shard_count]:
        saved_path = output / "jobs" / row["job_id"] / "result.json"
        if saved_path.exists():
            saved = json.loads(saved_path.read_text())
            if not Path(saved["wav"]).exists() or hashlib.sha256(Path(saved["wav"]).read_bytes()).hexdigest() != saved["audio_sha256"]:
                raise RuntimeError("Cached generated audio changed")
            continue
        mode = row["adapter_mode"]
        checkpoint = BASE / "training" / row.get("checkpoint_variant", mode) / "final" if mode else None
        if mode in {"lora", "joint"}:
            handler.model.decoder = PeftModel.from_pretrained(original_decoder, checkpoint / "generator_lora")
        style = None
        if mode in {"module", "joint"}:
            state = torch.load(checkpoint / "style_encoder.pt", map_location="cpu", weights_only=True)
            style = StyleConditionEncoder(**state["config"]).to(handler.device).eval()
            style.load_state_dict(state["state_dict"])
            reference = torch.load(row["reference_tensor"], map_location="cpu", weights_only=True)["reference_latents"]
            if row.get("reference_mode") == "removed":
                reference = torch.zeros_like(reference)
        try:
            with torch.no_grad():
                if style is None:
                    saved = generate(handler, row, output, plan["commit"])
                else:
                    with style_projector_hook(handler.model, style, reference, row["style_strength"]):
                        saved = generate(handler, row, output, plan["commit"])
            saved["pilot_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if checkpoint:
                saved["checkpoint_sha256"] = {str(p.relative_to(checkpoint)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in checkpoint.rglob("*") if p.is_file()}
            saved_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2))
            print(row["song"], row["arm"], row["seed"], saved["actual_nfe"], flush=True)
        finally:
            if isinstance(handler.model.decoder, PeftModel):
                # unload discards adapter layers without merging into the base decoder.
                original_decoder = handler.model.decoder.unload()
            handler.model.decoder = original_decoder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=BASE / "generation")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if not 0 <= args.shard_index < args.shard_count:
            raise ValueError("Invalid shard")
        run(args)
