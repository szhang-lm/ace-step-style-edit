"""Audit existing style training data and frozen decoder predictions; never train.

Reuses the cached pairs, adapter and official decoder used by the experiment.
Prediction losses and attention are diagnostics, not generated lyric accuracy.
"""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def coverage(reference, hypothesis):
    tokens = lambda text: re.findall(r"[a-z']+", text.lower())
    a, b = tokens(reference), tokens(hypothesis)
    matched = sum(block.size for block in
                  difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks())
    return matched / len(a)


def data_audit(base):
    plan_path = base / "plan.json"
    plan = json.loads(plan_path.read_text())
    training = json.loads((base / "training/representation_joint_v1/training_result.json").read_text())
    output = base / "two_stage_generation/generation"
    scored = json.loads((output / "objective_full_windows.json").read_text())
    generated = json.loads((output / "generation.json").read_text())["rows"]
    asr = {}
    for path in output.glob("asr_scores_shard*.json"):
        for row in json.loads(path.read_text()):
            if row["job_id"] in asr:
                raise ValueError("Duplicate ASR job")
            asr[row["job_id"]] = row
    rows = []
    for row in plan["rows"]:
        src, tgt = ("a", "b") if row["direction"] == "a_to_b" else ("b", "a")
        cache = json.loads(Path(row["tensor"]).with_suffix(".json").read_text())
        rows.append({"item_id": row["item_id"], "split": row["split"],
                     "source": row["source"], "target": row["target"],
                     "supplied_lyrics": row["lyrics"],
                     "target_unprompted_ASR": row[f"transcript_{tgt}"],
                     "lyrics_equal_source_ASR": row["lyrics"] == row[f"transcript_{src}"],
                     "lyrics_equal_target_ASR": row["lyrics"] == row[f"transcript_{tgt}"],
                     "target_ASR_coverage_of_source_lyrics": coverage(row["lyrics"], row[f"transcript_{tgt}"]),
                     "unique_word_Jaccard": row["transcript_overlap"],
                     "global_target_time_stretch_rate": row["warp_rate_b"],
                     "tensor_hash_matches_training": digest(row["tensor"]) == training["tensor_sha256"][row["item_id"]],
                     "source_hash_matches_cache": digest(row["source"]) == cache["source_sha256"],
                     "target_hash_matches_cache": digest(row["target"]) == cache["target_sha256"],
                     "shapes": cache["shapes"],
                     "human_verified": row["human_verified"],
                     "target_genre_verified": row["target_genre_verified"]})
    grouped = {}
    for row in generated:
        key = (row["original_song"], row["direction"], row["seed"])
        grouped.setdefault(str(key), []).append(row)
    recomputed = {
        arm: statistics.mean(coverage(r["lyrics"], asr[r["job_id"]]["text"])
                             for r in generated if r["arm"] == arm)
        for arm in scored["summary"]}
    checks = {"all_tensor_hashes_match": all(r["tensor_hash_matches_training"] for r in rows),
              "all_source_target_hashes_match": all(r["source_hash_matches_cache"] and
                                                     r["target_hash_matches_cache"] for r in rows),
              "plan_hash_matches_training": digest(plan_path) == training["plan_sha256"],
              "training_code_hash_matches": digest(HERE / "train_style_pilot.py") == training["runner_sha256"],
              "all_coverage_scores_reproduce": all(abs(recomputed[k] - scored["summary"][k]["coverage"]) < 1e-12
                                                   for k in recomputed),
              "same_source_context_across_arms_per_seed": all(len({r["decoder_calls"][0]["context_sha256"]
                                                                  for r in rs}) == 1 for rs in grouped.values()),
              "same_context_through_all_eight_steps": all(len(r["decoder_calls"]) == 8 and
                                                          len({c["context_sha256"] for c in r["decoder_calls"]}) == 1
                                                          for r in generated)}
    if not all(checks.values()):
        raise ValueError(f"Saved experiment integrity failed: {checks}")
    return {"checks": checks, "pairs": rows, "recomputed_coverage": recomputed,
            "training_steps": training["steps"], "world_size": training["world_size"],
            "train_directions": sum(r["split"] == "train" for r in rows),
            "validation_directions": sum(r["split"] == "validation" for r in rows),
            "training_sample_presentations": sum(map(len, training["sampled_item_ids_by_rank"])),
            "scope": "ASR differences are not verified actual lyric differences; same-word overlap does not verify timing"}


def decoder_audit(base, gpu, attention=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    sys.path.insert(0, str(snapshot))
    import torch
    from transformers import AutoModel
    from peft import PeftModel
    from music_style_condition import MusicStyleConditioner, replace_style_caption
    torch.set_num_threads(2)
    device = "cuda:0"
    model = AutoModel.from_pretrained(snapshot / "checkpoints/acestep-v15-turbo",
        trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    plan = json.loads((base / "plan.json").read_text())["rows"]
    data = {r["item_id"]: {k: v.to(device) for k, v in
            torch.load(r["tensor"], map_location="cpu", weights_only=True).items()} for r in plan}
    stages = {"pretrained": base / "representation_pretraining/style_encoder.pt",
              "joint": base / "training/representation_joint_v1/final/style_encoder.pt"}
    tokens = {}
    precision = []
    with torch.no_grad():
        for name, path in stages.items():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            adapter = MusicStyleConditioner(**saved["config"]).to(device).eval()
            adapter.load_state_dict(saved["state_dict"])
            for row in plan:
                features = data[row["item_id"]]["music_segment_features"].float()
                precise = adapter(features)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    training_precision = adapter(features)
                tokens[name, row["item_id"]] = precise
                precision.append({"stage": name, "item_id": row["item_id"],
                                  "generation_token_rms": float(precise.square().mean().sqrt()),
                                  "autocast_relative_difference": float((precise - training_precision.float()).norm() / precise.norm())})
    records = []
    for arm in ("official_neutral", "pretrained_frozen", "joint_adapter_frozen", "joint_adapter_lora"):
        if arm == "joint_adapter_lora":
            model.decoder = PeftModel.from_pretrained(model.decoder, base / "training/representation_joint_v1/final/generator_lora").eval()
        for row in plan:
            if attention and row["split"] != "validation":
                continue
            pair = data[row["item_id"]]
            states, mask = pair["encoder"], pair["encoder_mask"]
            if arm != "official_neutral":
                token = tokens["pretrained" if arm == "pretrained_frozen" else "joint", row["item_id"]]
                states, mask = replace_style_caption(states, mask, torch.zeros_like(mask), token)
            generator = torch.Generator(device=device).manual_seed(20261203)
            noise = torch.randn(pair["target"].shape, device=device, dtype=torch.bfloat16, generator=generator)
            with torch.no_grad():
                for value in (0.2, 0.5, 0.8, 1.0):
                    t = torch.tensor([value], device=device, dtype=torch.bfloat16)
                    xt = t[:, None, None] * noise + (1 - t[:, None, None]) * pair["target"]
                    decoder_output = model.decoder(hidden_states=xt, timestep=t, timestep_r=t,
                        attention_mask=torch.ones_like(xt[..., 0]), encoder_hidden_states=states,
                        encoder_attention_mask=mask, context_latents=pair["context"],
                        output_attentions=attention)
                    prediction = decoder_output[0]
                    record = {"arm": arm, "item_id": row["item_id"], "split": row["split"], "t": value,
                              "target_cover_flow_MSE": float((prediction.float() - (noise - pair["target"]).float()).square().mean())}
                    if value == 1.0:
                        record["source_reconstruction_flow_MSE"] = float((prediction.float() - (noise - pair["source"]).float()).square().mean())
                    if attention and arm != "official_neutral":
                        record["style_attention_mass_by_layer"] = [float(weights[..., -8:].float().sum(-1).mean())
                                                                  for weights in decoder_output[2] if weights is not None]
                    records.append(record)
        if arm == "joint_adapter_lora":
            model.decoder = model.decoder.unload()
        print(json.dumps({"completed_diagnostic_arm": arm, "records": len(records)}), flush=True)
    summary = {}
    for arm in {r["arm"] for r in records}:
        summary[arm] = {}
        for split in ("train", "validation"):
            if attention and split == "train":
                continue
            summary[arm][split] = {str(t): statistics.mean(r["target_cover_flow_MSE"] for r in records
                                                         if r["arm"] == arm and r["split"] == split and r["t"] == t)
                                   for t in (0.2, 0.5, 0.8, 1.0)}
    return {"rows": records, "summary": summary, "adapter_precision": precision,
            "scope": "fixed cached source context; prediction MSE is not lyric or style effectiveness",
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decoder", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = "attention_audit.json" if args.attention else "decoder_audit.json" if args.decoder else "data_audit.json"
    path = args.output_dir / filename
    if path.exists():
        raise FileExistsError("Use a new audit directory; preserve existing evidence")
    result = decoder_audit(args.base_dir, args.gpu, args.attention) if args.decoder or args.attention else data_audit(args.base_dir)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"saved": str(path), "checks": result.get("checks"), "summary": result.get("summary")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
