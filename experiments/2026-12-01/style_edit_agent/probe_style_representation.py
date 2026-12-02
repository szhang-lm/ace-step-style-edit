"""Inspect reference information without invoking ACE or using generation scores."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from music_style_condition import MusicStyleConditioner

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"


def views(features):
    """Use disjoint contiguous halves, never two copies of the full recording."""
    if features.shape[0] < 4:
        raise ValueError("Need at least four reference windows")
    cut = features.shape[0] // 2
    return features[:cut], features[cut:]


def evaluate_vectors(first, second, names, train_count):
    first, second = first.float(), second.float()
    normalized = torch.nn.functional.normalize(first, dim=-1)
    normalized_second = torch.nn.functional.normalize(second, dim=-1)
    similarity = normalized @ normalized_second.T
    correct = similarity.diag()
    off = similarity[~torch.eye(len(names), dtype=torch.bool)]
    centered = first - first[:train_count].mean(0)
    centered_second = second - first[:train_count].mean(0)
    centered_similarity = torch.nn.functional.normalize(centered, dim=-1) @ torch.nn.functional.normalize(centered_second, dim=-1).T
    singular = torch.linalg.svdvals(first - first.mean(0))
    probabilities = singular.square() / singular.square().sum().clamp_min(1e-12)
    rank = float(torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()))
    held = similarity[train_count:, train_count:]
    centered_held = centered_similarity[train_count:, train_count:]
    n = len(held)
    return {
        "same_recording_mean_cosine": float(correct.mean()),
        "different_recording_mean_cosine": float(off.mean()),
        "all_recordings_top1": float((similarity.argmax(1) == torch.arange(len(names))).float().mean()),
        "heldout_recording_top1": float((held.argmax(1) == torch.arange(n)).float().mean()),
        "heldout_centered_top1": float((centered_held.argmax(1) == torch.arange(n)).float().mean()),
        "heldout_candidate_count": n,
        "heldout_chance_top1": 1 / n,
        "reference_effective_rank": rank,
        "reference_between_std": float(first.std(0, unbiased=False).square().mean().sqrt()),
        "rows": [{"item_id": names[i], "split": "train" if i < train_count else "validation",
                  "same_recording_cosine": float(correct[i]),
                  "highest_other_recording_cosine": float(torch.cat([similarity[i, :i], similarity[i, i + 1:]]).max()),
                  "retrieved_recording": names[int(similarity[i].argmax())]}
                 for i in range(len(names))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="Additional independently pretrained adapter to inspect")
    args = parser.parse_args()
    base = args.base_dir
    output = args.output_dir or base / "representation_probe"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    plan = json.loads((base / "plan.json").read_text())
    rows = sorted(plan["rows"], key=lambda r: (r["split"] != "train", r["item_id"]))
    names = [r["item_id"] for r in rows]
    train_count = sum(r["split"] == "train" for r in rows)
    pairs, provenance = [], []
    for row in rows:
        path = Path(row["music_features"])
        metadata = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["output_sha256"]:
            raise ValueError("Reference feature cache changed")
        features = torch.load(path, weights_only=True, map_location="cpu")["segment_features"].float()
        pairs.append(views(features))
        windows = metadata["windows_seconds"]
        cut = features.shape[0] // 2
        provenance.append({"item_id": row["item_id"], "split": row["split"],
                           "features_sha256": metadata["output_sha256"],
                           "view_a_windows": windows[:cut], "view_b_windows": windows[cut:]})
    probes = {}
    # Same all-layer statistics as the adapter receives, without its compression.
    raw = [torch.stack([p[v].mean(0).flatten() for p in pairs]) for v in (0, 1)]
    probes["frozen_MERT_all_layers"] = evaluate_vectors(*raw, names, train_count)
    checkpoints = {name: base / "training/music_adapter" / name / "style_encoder.pt"
                   for name in ("initial", "final")}
    if args.checkpoint:
        checkpoints["representation_pretrained"] = args.checkpoint
    for name, path in checkpoints.items():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        module = MusicStyleConditioner(**saved["config"]).eval()
        module.load_state_dict(saved["state_dict"])
        with torch.no_grad():
            vectors = [torch.cat([module(p[v][None]).flatten(1) for p in pairs]) for v in (0, 1)]
        probes[name] = evaluate_vectors(*vectors, names, train_count)
        probes[name]["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"protocol": "disjoint_recording_half_retrieval_v1", "reference_recordings": len(rows),
              "training_songs": len(plan["training_songs"]), "validation_songs": len(plan["validation_songs"]),
              "reference_views": provenance, "probes": probes,
              "ACE_invoked": False, "human_style_labels": 0,
              "limits": ["Same-recording retrieval is reference-information diagnosis, not genre/style accuracy.",
                         "Singer, recording and content can explain matching; same-song covers are distinct candidates.",
                         "Only two development validation songs; not a final independent style benchmark.",
                         "Centered cosine removes a common bias but does not prove generator compatibility."]}
    (output / "representation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 适配器表征独立检查", "", "不调用ACE。同录音非重叠前/后半部分互相检索。验证为2首歌的4个版本，随机命中率25%。", "",
             "| 表征 | 同录音相似度 | 不同录音相似度 | 验证检索命中 | 去公共均值后命中 | 不同参考有效秩 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, values in probes.items():
        lines.append(f"| {name} | {values['same_recording_mean_cosine']:.6f} | {values['different_recording_mean_cosine']:.6f} | "
                     f"{values['heldout_recording_top1']:.1%} | {values['heldout_centered_top1']:.1%} | {values['reference_effective_rank']:.2f} |")
    lines += ["", "同录音检索仅检验参考信息有没有被保留。没有可信风格标签，不能称曲风表征已经有效；需要同曲风不同歌曲及不同曲风同歌曲的对照。", "",
              "没有经过ACE，以上分数也不证明ACE认识新条件。生成器接入须独立比较适配器单独训练与联合训练，并检查歌词保持及错配参考。"]
    (output / "表征检查.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({name: {k: v for k, v in values.items() if k != "rows"}
                      for name, values in probes.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
