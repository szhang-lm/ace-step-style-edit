"""Inspect native text conditions and cached MERT adapter features without training."""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"
OUTPUT = BASE / "feature_shape_audit_20261202"


def summarize(tensor):
    x = tensor.detach().float().cpu()
    result = {"shape": list(x.shape), "finite": bool(x.isfinite().all()),
              "mean": float(x.mean()), "std": float(x.std(unbiased=False)),
              "rms": float(x.square().mean().sqrt()), "abs_max": float(x.abs().max())}
    if x.ndim == 3 and x.shape[1] > 1:
        import torch
        normalized = torch.nn.functional.normalize(x[0], dim=-1)
        similarity = normalized @ normalized.T
        selected = ~torch.eye(len(normalized), dtype=torch.bool)
        result["within_sequence_token_cosine"] = float(similarity[selected].mean())
    return result


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(snapshot / "checkpoints")
    sys.path.insert(0, str(HERE.parents[2] / "ACE-Step-1.5/experiments"))
    sys.path.insert(0, str(snapshot))
    import torch
    from acestep.handler import AceStepHandler
    from paired_allocator_setup import prepare_pair_inputs
    from music_style_condition import MusicStyleConditioner
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=False)
    row = json.loads((BASE / "plan.json").read_text())["rows"][0]
    handler = AceStepHandler()
    status, ok = handler.initialize_service(project_root=str(snapshot), config_path="acestep-v15-turbo",
        device="cuda", use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.eval().requires_grad_(False)
    captured = {}

    def capture_text(module, args, output):
        captured["full_text_encoder_output"] = args[0].detach().cpu()
        captured["full_text_after_projection"] = output.detach().cpu()

    def capture_lyrics(module, args, kwargs, output):
        captured["lyrics_after_encoder"] = output.last_hidden_state.detach().cpu()

    def capture_timbre(module, args, output):
        captured["timbre_after_encoder"] = output[0].detach().cpu()

    handles = [handler.model.encoder.text_projector.register_forward_hook(capture_text),
               handler.model.encoder.lyric_encoder.register_forward_hook(capture_lyrics, with_kwargs=True),
               handler.model.encoder.timbre_encoder.register_forward_hook(capture_timbre)]
    try:
        description = json.loads(Path(row["description"]).read_text())["detailed_caption"]
        with torch.no_grad(), patch.object(handler, "process_reference_audio",
                                           return_value=torch.zeros(2, 30 * handler.sample_rate)):
            native = prepare_pair_inputs(handler, source=Path(row["source"]), target=Path(row["target"]),
                                         lyrics=row["lyrics"], caption=description)
    finally:
        for handle in handles:
            handle.remove()
    captured["packed_native_condition"] = native["encoder"].cpu()
    pair = torch.load(row["tensor"], map_location="cpu", weights_only=True)
    captured["caption_only_encoder_output"] = pair["detailed_text_features"]
    with torch.no_grad():
        captured["caption_only_after_projection"] = handler.model.encoder.text_projector(
            pair["detailed_text_features"].to(handler.device)).cpu()
    captured["MERT_window_layer_statistics"] = pair["music_segment_features"]
    stages = {"initial": BASE / "training/music_adapter/initial/style_encoder.pt",
              "pretrained": BASE / "representation_pretraining/style_encoder.pt",
              "joint": BASE / "training/representation_joint_v1/final/style_encoder.pt"}
    for name, path in stages.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        adapter = MusicStyleConditioner(**saved["config"]).eval()
        adapter.load_state_dict(saved["state_dict"])
        with torch.no_grad():
            features = pair["music_segment_features"].float()
            tokens = adapter(features)
            reversed_tokens = adapter(features.flip(1))
        captured[f"style_tokens_{name}"] = tokens
        captured[f"window_order_delta_{name}"] = (tokens - reversed_tokens).abs().max()
    config = json.loads((HERE / "style_module_v2/models/MERT-v1-95M/config.json").read_text())
    frames = 5 * 24000
    for kernel, stride in zip(config["conv_kernel"], config["conv_stride"]):
        frames = (frames - kernel) // stride + 1
    result = {"example": row["item_id"], "native_caption": description,
              "shapes_and_statistics": {name: summarize(value) for name, value in captured.items()},
              "MERT_5_second_state_shape_from_config": [1, frames, config["hidden_size"]],
              "MERT_states": config["num_hidden_layers"] + 1,
              "style_checkpoint_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                           for name, path in stages.items()},
              "scope": "one_recording_shape_and_distribution_audit_not_style_recognition",
              "native_text_is_caption_plus_instruction_and_metadata": True,
              "audio_adapter_discards_window_frame_order": True,
              "audio_adapter_has_no_window_position_encoding": True}
    torch.save(captured, OUTPUT / "captured_features.pt")
    (OUTPUT / "feature_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
