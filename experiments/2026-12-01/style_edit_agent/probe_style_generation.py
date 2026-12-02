"""Load saved style and generator adapters and verify actual generation integration."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    """Compare zero/nonzero and mismatched reference settings on one smoke song."""
    gpu = int(sys.argv[1])
    arm = sys.argv[2]
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(snapshot / "checkpoints")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(snapshot))
    # PEFT imports can query CUDA; set visibility before importing any ML library.
    import torch
    from peft import PeftModel
    from style_condition import StyleConditionEncoder, style_projector_hook
    from run_official_baseline import generate

    from acestep.handler import AceStepHandler
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(snapshot), config_path="acestep-v15-turbo", device="cuda",
        use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    directory = HERE / "style_module_v1/smoke"
    manifest = json.loads((directory / "manifest.json").read_text())
    pair = torch.load(directory / "pair.pt", weights_only=True, map_location="cpu")
    reference = pair["reference_latents"]
    checkpoint = torch.load(directory / "style_encoder.pt", weights_only=True,
                            map_location="cpu")
    style = StyleConditionEncoder(**checkpoint["config"]).to(handler.device).eval()
    style.load_state_dict(checkpoint["state_dict"])
    if arm != "A":
        handler.model.decoder = PeftModel.from_pretrained(
            handler.model.decoder, directory / "generator_lora", is_trainable=False)
    if arm == "D":
        # Wrong-reference control is explicitly the source, not a true style match.
        reference = pair["source"][:, :75]
    strength = 0 if arm in {"A", "B"} else 1
    row = {
        "song": "America", "genre": "folk", "arm": arm, "method": "style_smoke",
        "source": manifest["source"], "reference_audio": None,
        "source_sha256": hashlib.sha256(Path(manifest["source"]).read_bytes()).hexdigest(),
        "lyrics": next(r["transcript_a"] for r in json.loads((HERE.parents[2] /
            "ACE-Step-1.5/experiments/data/covers80_dynamic/manifest_asr.json").read_text()
        )["pairs"] if r["song"] == "America"),
        "caption": manifest["caption"], "vocal_language": "en", "asr_language": "English",
        "duration_requested": 20.0, "steps": 8, "seed": 20261201,
        "shift": 3.0, "dcw_enabled": None, "audio_cover_strength": 0.8,
        "cover_noise_strength": 0.0, "request_id": "style_integration_smoke",
        "purpose": "integration_only_not_generalization_or_style_effectiveness",
        "requirements": {"style_attributes": [], "instrument_preferences": [],
                         "rhythm_preferences": [], "avoid": []},
        "style_strength": strength, "style_reference": "source" if arm == "D" else "target_disjoint",
        "style_checkpoint_sha256": hashlib.sha256((directory / "style_encoder.pt").read_bytes()).hexdigest()}
    row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
    projected = []

    def observe(module, args, output):
        projected.append({"shape": list(output.shape), "norm": float(output.float().norm())})

    handler.model.eval().requires_grad_(False)
    output = directory / "integration_generation"
    output.mkdir(exist_ok=True)
    hook = handler.model.encoder.text_projector.register_forward_hook(observe)
    try:
        with torch.no_grad(), style_projector_hook(handler.model, style, reference, strength):
            saved = generate(handler, row, output, "ca1e85fe9430179831e6bc6be790c332190a3866")
    finally:
        hook.remove()
    saved["style_projector_calls"] = projected
    saved["probe_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output / "jobs" / row["job_id"] / "result.json").write_text(json.dumps(saved, indent=2))
    print(json.dumps({"arm": arm, "wav": saved["wav"], "sha256": saved["audio_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
