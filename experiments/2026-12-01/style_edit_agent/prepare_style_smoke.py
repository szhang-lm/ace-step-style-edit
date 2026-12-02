"""Cache one screened real pair for a generator training-path smoke test only."""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"


def main():
    """Use existing paired preprocessing and a reference outside the target clip."""
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(snapshot / "checkpoints")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(ACE / "experiments"))
    sys.path.insert(0, str(snapshot))
    import numpy as np
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from paired_allocator_setup import prepare_pair_inputs

    torch.set_num_threads(2)
    torch.manual_seed(20261201)
    np.random.seed(20261201)
    directory = HERE / "style_module_v1/smoke"
    directory.mkdir(parents=True, exist_ok=True)
    record = next(r for r in json.loads(
        (ACE / "experiments/data/covers80_dynamic/manifest_asr.json").read_text()
    )["pairs"] if r["song"] == "America")
    source, target = ACE / record["version_a"], ACE / record["version_b"]
    # Reference comes from a different temporal region of the same recording.
    reference_original = ACE / record["source_b"]
    import librosa
    start = record["start_b"] + record["original_duration_b"] + 5.0
    reference, sr = librosa.load(reference_original, sr=48000, mono=False,
                                 offset=start, duration=3.0)
    if reference.shape[-1] < 2 * sr:
        raise ValueError("Disjoint reference crop is too short")
    reference_path = directory / "reference_disjoint.wav"
    sf.write(reference_path, reference.T, sr)

    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(snapshot), config_path="acestep-v15-turbo", device="cuda",
        use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.eval().requires_grad_(False)
    captured = {}

    def capture(module, args, output):
        captured["text"] = args[0].detach()

    hook = handler.model.encoder.text_projector.register_forward_hook(capture)
    caption = ("A vocal song in the musical style and arrangement of "
               f"{record['artist_b']}. Retain the original lyrics and vocal melody.")
    try:
        # Match the native no-reference baseline. This patch only replaces the
        # helper's hardcoded source-reference input with official silence input.
        with patch.object(handler, "process_reference_audio",
                          return_value=torch.zeros(2, 30 * handler.sample_rate)):
            pair = prepare_pair_inputs(handler, source=source, target=target,
                                       lyrics=record["transcript_a"], caption=caption)
    finally:
        hook.remove()
    reference_audio = handler.process_src_audio(str(reference_path))
    with torch.no_grad(), handler._load_model_context("vae"):
        reference_latents = handler._encode_audio_to_latents(reference_audio).unsqueeze(0)
    ntext = captured["text"].shape[1]
    valid = int(pair["encoder_mask"][0].sum())
    if valid < ntext:
        raise RuntimeError("Text span cannot be located in packed official conditions")
    mask = torch.zeros_like(pair["encoder_mask"], dtype=torch.bool)
    mask[:, valid - ntext:valid] = True
    tensors = {**pair, "reference_latents": reference_latents,
               "target_text": captured["text"].mean(dim=1), "text_token_mask": mask}
    torch.save({k: v.detach().cpu().contiguous() for k, v in tensors.items()},
               directory / "pair.pt")
    manifest = {
        "purpose": "training_path_smoke_only_not_formal_effectiveness",
        "song": "America", "independent_pairs": 1, "caption": caption,
        "source": str(source), "target": str(target),
        "reference": str(reference_path), "reference_original": str(reference_original),
        "reference_start_seconds": start, "reference_duration_seconds": 3.0,
        "target_original_start": record["start_b"],
        "target_original_duration": record["original_duration_b"],
        "reference_disjoint_from_target": True,
        "same_recording_reference": True, "target_genre_verified": False,
        "human_lyrics_verified": False,
        "tensor_sha256": hashlib.sha256((directory / "pair.pt").read_bytes()).hexdigest(),
        "shapes": {k: list(v.shape) for k, v in tensors.items()}}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
