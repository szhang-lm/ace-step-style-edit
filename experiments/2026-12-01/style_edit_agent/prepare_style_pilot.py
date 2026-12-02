"""Reuse paired preprocessing for a song-disjoint, automatically screened pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"
OUTPUT = HERE / "style_module_v1/pilot_v2"


def plan():
    """Freeze a small development split, without claiming a clean final test."""
    audit = HERE / "style_module_v1/data_quality_v2/data_audit.json"
    eligible = [r for r in json.loads(audit.read_text())["pairs"] if r["eligible_auto_proxy"]]
    eligible.sort(key=lambda r: hashlib.sha256(("style_pilot_v2:" + r["song"]).encode()).hexdigest())
    if len(eligible) < 6:
        raise ValueError("Need at least six screened songs before a multi-song pilot")
    validation_songs = {r["song"] for r in eligible[:2]}
    rows = []
    for record in eligible:
        for direction, src, tgt in (("a_to_b", "a", "b"), ("b_to_a", "b", "a")):
            row = {**record, "direction": direction,
                "split": "validation" if record["song"] in validation_songs else "train",
                "source": str(ACE / record[f"version_{src}"]),
                "target": str(ACE / record[f"version_{tgt}"]),
                "lyrics": record[f"transcript_{src}"],
                "caption": (f"A vocal song in the musical style and arrangement of {record[f'artist_{tgt}']}. "
                            "Retain the original lyrics in their original order and the main vocal melody."),
                "reference_original": str(ACE / record[f"source_{tgt}"]),
                "reference_start": record[f"start_{tgt}"] + (record["original_duration_b"] if tgt == "b" else 20) + 5,
                "reference_duration": 3.0}
            row["item_id"] = f"{record['song']}_{direction}"
            row["tensor"] = str(OUTPUT / "cache" / (row["item_id"] + ".pt"))
            row["reference"] = str(OUTPUT / "references" / (row["item_id"] + ".wav"))
            rows.append(row)
    value = {"protocol": "screened_bidirectional_reference_condition_pilot_v2", "rows": rows,
        "data_audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "independent_songs": len(eligible), "validation_songs": sorted(validation_songs),
        "split_rule": "first_two_SHA256_style_pilot_v2_song_IDs_validation_other_songs_train",
        "reference_disjoint_from_target": True, "same_recording_reference": True,
        "target_genre_labels": 0, "human_verified": 0,
        "evaluation_scope": "new_style_adapters_song_holdout_not_final_test_or_unseen_base_pretraining",
        "prior_exposure_audit": "old_manifest_training_pool; no_final_test_claim"}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(exist_ok=True)
    path = OUTPUT / "plan.json"
    encoded = json.dumps(value, ensure_ascii=False, indent=2)
    if path.exists() and path.read_text() != encoded:
        raise FileExistsError("Frozen pilot plan changed")
    path.write_text(encoded)
    print(json.dumps({"songs": len(eligible), "validation_songs": sorted(validation_songs), "pairs": len(rows)}))


def cache(args):
    """Cache official no-reference conditions and a disjoint short target reference."""
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(snapshot / "checkpoints")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(ACE / "experiments"))
    sys.path.insert(0, str(snapshot))
    import librosa
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from paired_allocator_setup import prepare_pair_inputs
    torch.set_num_threads(2)
    rows = json.loads((OUTPUT / "plan.json").read_text())["rows"][args.shard_index::args.shard_count]
    handler = AceStepHandler()
    status, ok = handler.initialize_service(project_root=str(snapshot), config_path="acestep-v15-turbo",
        device="cuda", use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    handler.model.eval().requires_grad_(False)
    for row in rows:
        target = Path(row["tensor"])
        if target.exists():
            raise FileExistsError("Cache already exists; explicit verified resume required")
        reference, sr = librosa.load(row["reference_original"], sr=48000, mono=False,
                                    offset=row["reference_start"], duration=row["reference_duration"])
        if reference.shape[-1] < 2.9 * sr:
            raise ValueError(f"Insufficient disjoint reference: {row['item_id']}")
        Path(row["reference"]).parent.mkdir(exist_ok=True)
        sf.write(row["reference"], reference.T, sr)
        captured = {}
        def capture(module, inputs, output):
            captured["text"] = inputs[0].detach()
        hook = handler.model.encoder.text_projector.register_forward_hook(capture)
        try:
            with torch.no_grad(), patch.object(handler, "process_reference_audio",
                    return_value=torch.zeros(2, 30 * handler.sample_rate)):
                pair = prepare_pair_inputs(handler, source=Path(row["source"]), target=Path(row["target"]),
                                           lyrics=row["lyrics"], caption=row["caption"])
        finally:
            hook.remove()
        audio = handler.process_src_audio(row["reference"])
        with torch.no_grad(), handler._load_model_context("vae"):
            reference_latents = handler._encode_audio_to_latents(audio).unsqueeze(0)
        ntext, valid = captured["text"].shape[1], int(pair["encoder_mask"][0].sum())
        if valid < ntext:
            raise ValueError("Invalid packed caption span")
        mask = torch.zeros_like(pair["encoder_mask"], dtype=torch.bool)
        mask[:, valid - ntext:valid] = True
        pair.update(reference_latents=reference_latents, target_text=captured["text"].mean(1), text_token_mask=mask)
        target.parent.mkdir(exist_ok=True)
        torch.save({k: v.cpu().contiguous() for k, v in pair.items()}, target)
        (target.with_suffix(".json")).write_text(json.dumps({**row,
            "tensor_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(Path(row["reference"]).read_bytes()).hexdigest(),
            "shapes": {k: list(v.shape) for k, v in pair.items()}}, indent=2))
        print(row["item_id"], row["split"], "cached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    args = parser.parse_args()
    if args.plan:
        plan()
    else:
        if not 0 <= args.shard_index < args.shard_count:
            raise ValueError("Invalid shard")
        cache(args)
