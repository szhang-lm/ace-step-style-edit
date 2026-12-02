"""Locate query redundancy; optionally capture genuine frozen MERT frame outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from music_style_condition import MusicStyleConditioner, recording_windows

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"
OUT = BASE / "mapping_trace_20261202"


def statistics(x):
    x = x.detach().float().cpu().reshape(-1, x.shape[-1])
    n = len(x)
    centered = x - x.mean(0)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    probability = energy / energy.sum().clamp_min(1e-12)
    normalized = torch.nn.functional.normalize(x, dim=-1)
    return {"count": n, "dimension": x.shape[-1],
            "rms": float(x.square().mean().sqrt()),
            "centered_rms": float(centered.square().mean().sqrt()),
            "centered_energy_fraction": float(centered.square().sum() / x.square().sum().clamp_min(1e-12)),
            "pair_cosine": float(((normalized.sum(0).square().sum() - n) / (n * (n - 1)))) if n > 1 else None,
            "effective_rank": float(torch.exp(-(probability * probability.clamp_min(1e-12).log()).sum()))}


def trace(adapter, features):
    stages = {}
    mixed = torch.einsum("bslf,l->bsf", features, adapter.layer_weights.softmax(0))
    memory = adapter.input_projection(mixed)
    queries = adapter.queries[None]
    stages.update(mixed_layer_statistics=mixed, projected_window_memory=memory, initial_queries=queries)
    for i, block in enumerate(adapter.blocks):
        normalized = block.memory_norm(memory)
        update, weights = block.cross_attention(block.query_norm(queries), normalized, normalized,
                                                need_weights=True, average_attn_weights=False)
        stages[f"block{i}_cross_update"] = update
        stages[f"block{i}_attention_rows"] = weights.flatten(0, 1)
        queries = queries + update
        stages[f"block{i}_after_cross"] = queries
        normalized = block.self_norm(queries)
        queries = queries + block.self_attention(normalized, normalized, normalized, need_weights=False)[0]
        stages[f"block{i}_after_self"] = queries
        queries = queries + block.ff(block.ff_norm(queries))
        stages[f"block{i}_after_ff"] = queries
    stages["output"] = adapter.output_projection(queries)
    torch.testing.assert_close(stages["output"], adapter(features), atol=2e-6, rtol=2e-5)
    return stages


def mapping():
    paths = {"initial": BASE / "training/music_adapter/initial/style_encoder.pt",
             "pretrained": BASE / "representation_pretraining/style_encoder.pt",
             "joint": BASE / "training/representation_joint_v1/final/style_encoder.pt"}
    rows = json.loads((BASE / "plan.json").read_text())["rows"]
    report = {"scope": "query_redundancy_and_reference_information_not_genre_accuracy", "checkpoints": {}, "rows": []}
    for name, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        adapter = MusicStyleConditioner(**saved["config"]).eval()
        adapter.load_state_dict(saved["state_dict"])
        vectors = []
        with torch.no_grad():
            for row in rows:
                features = torch.load(row["music_features"], map_location="cpu", weights_only=True)["segment_features"][None].float()
                stages = trace(adapter, features)
                report["rows"].append({"checkpoint": name, "item_id": row["item_id"], "split": row["split"],
                                       "stages": {k: statistics(v) for k, v in stages.items()}})
                vectors.append(stages["output"].mean(1))
                if row["split"] == "validation":
                    torch.save({k: v.cpu() for k, v in stages.items()}, OUT / f"{row['item_id']}_{name}_trace.pt")
        report["checkpoints"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "between_reference_output": statistics(torch.cat(vectors)),
                                      "layer_mix": adapter.layer_weights.softmax(0).tolist()}
    (OUT / "mapping_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"mapping_completed": len(report["rows"]), "checkpoints": report["checkpoints"]}), flush=True)


def raw(rank, world):
    import librosa
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    os.environ["HF_HUB_OFFLINE"] = "1"
    model_dir = HERE / "style_module_v2/models/MERT-v1-95M"
    verification = json.loads((model_dir / "verified_download.json").read_text())
    for name, entry in verification["files"].items():
        p = model_dir / name
        with p.open("rb") as f: digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != entry["sha256"]: raise ValueError(f"Changed MERT file {name}")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True).cuda().eval().requires_grad_(False)
    rows = [r for r in json.loads((BASE / "plan.json").read_text())["rows"] if r["split"] == "validation"][rank::world]
    for row in rows:
        meta = json.loads(Path(row["music_features"]).with_suffix(".json").read_text())
        cached = torch.load(row["music_features"], map_location="cpu", weights_only=True)["segment_features"]
        audio, sr = librosa.load(meta["audio"], sr=processor.sampling_rate, mono=True)
        windows = recording_windows(len(audio), sr, excluded=meta["excluded_seconds"])
        if len(windows) != len(cached): raise ValueError("Window mismatch")
        measured, snapshots = [], {}
        selected = {0, len(windows)//2, len(windows)-1}
        with torch.inference_mode():
            for i, (left, right) in enumerate(windows):
                values = processor(audio[left:right], sampling_rate=sr, return_tensors="pt").input_values
                if values.shape[-1] < sr: values = torch.nn.functional.pad(values, (0, sr-values.shape[-1]))
                hidden = model(values.cuda(), output_hidden_states=True).hidden_states
                valid = max(1, int(model._get_feat_extract_output_lengths(torch.tensor(right-left))))
                summaries = []
                layer_info = []
                for layer, state in enumerate(hidden):
                    frames = state[0, :valid].float().cpu()
                    summaries.append(torch.cat([frames.mean(0), frames.std(0, unbiased=False)]))
                    if i in selected:
                        layer_info.append({"layer": layer, "shape": list(state.shape), "valid_frames": valid,
                                           **statistics(frames)})
                        snapshots[f"window{i}_layer{layer}"] = frames.half()
                recomputed = torch.stack(summaries)
                measured.append({"window": i, "seconds": [left/sr,right/sr], "max_cache_delta": float((recomputed-cached[i]).abs().max()),
                                 "relative_cache_error": float((recomputed-cached[i]).norm()/cached[i].norm()), "layers": layer_info})
                print(json.dumps({"raw_reference": row["item_id"], "window": i+1, "total": len(windows)}), flush=True)
        torch.save(snapshots, OUT / f"{row['item_id']}_raw_frame_samples.pt")
        (OUT / f"{row['item_id']}_raw_audit.json").write_text(json.dumps({"item_id": row["item_id"], "encoder_frozen": True,
            "model_revision": verification["revision"], "audio_sha256": meta["audio_sha256"], "windows": measured,
            "all_eligible_audio_processed": True, "saved_frame_windows": sorted(selected), "style_accuracy_test": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.raw: raw(args.rank, args.world)
    else: mapping()
