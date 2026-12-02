"""Summarize completed audits and smoke scores without overstating evidence."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from build_reports import merged_scores
from objective_results import word_errors

HERE = Path(__file__).resolve().parent
ACE = HERE.parents[2] / "ACE-Step-1.5"


def write_json(path, data):
    """Persist human-readable evidence."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def summarize_smoke():
    """Report matched integration arms, explicitly on the training song."""
    output = HERE / "style_module_v1/smoke/integration_generation"
    generation = json.loads((output / "generation.json").read_text())
    ids = {row["job_id"] for row in generation["rows"]}
    acoustic = merged_scores(output, "acoustic_scores", ids)
    asr = merged_scores(output, "asr_scores", ids)
    rows = [{**row, **acoustic[row["job_id"]], "coverage": asr[row["job_id"]]["coverage"],
             "asr_text": asr[row["job_id"]]["text"],
             **word_errors(row["lyrics"], asr[row["job_id"]]["text"])}
            for row in generation["rows"]]
    write_json(output / "objective_results.json", {"rows": rows,
        "scope": "same_training_song_8_steps_integration_not_independent_effectiveness",
        "target_genre_label": "folk_unverified_legacy_probe_label",
        "independent_LoRA_only_training": False, "human_verified": False})
    descriptions = {"A": "官方原版", "B": "联合训练权重，关闭风格模块",
                    "C": "联合训练权重，正确的目标参考", "D": "联合训练权重，换成原歌参考"}
    lines = ["# 风格接入小测：客观结果", "",
        "仅一首训练用过的 America，同种子、同文字、8 次实际生成评估。不是未见歌曲效果。",
        "B 不是独立训练的仅 LoRA 消融；folk 为旧小测标签，未人工核验。", "",
        "| 顺序 | 方法 | 歌词覆盖率 | 词错误率 | 曲风增益 | 色度相似度 |",
        "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['arm']} | {descriptions[row['arm']]} | {row['coverage']:.1%} | "
                     f"{row['word_error_rate']:.1%} | {row['genre_gain']:+.4f} | {row['chroma_similarity']:.4f} |")
    lines += ["", "正确参考在这个样本上比关闭模块和原歌参考有更高的曲风代理分数，歌词覆盖率相同。",
              "这支持继续做独立训练和未见歌曲验证，不能证明风格解耦、主唱旋律保留或系统全面提升。"]
    (output / "客观结果.md").write_text("\n".join(lines) + "\n")


def audit_data():
    """Require complete unprompted transcripts, then apply disclosed data filters."""
    output = HERE / "style_module_v1/data_quality_v2"
    generation = json.loads((output / "generation.json").read_text())
    ids = {row["job_id"] for row in generation["rows"]}
    asr = merged_scores(output, "asr_scores", ids)
    source_asr = {}
    for path in sorted(output.glob("source_asr_checks_shard*.json")):
        source_asr.update(json.loads(path.read_text()))
    if len(source_asr) != 80:
        raise ValueError("Source checks not complete")
    manifest = json.loads((ACE / "experiments/data/covers80_dynamic/manifest_asr.json").read_text())
    old = {row["song"]: row for row in manifest["pairs"]}
    rows = []
    for item in generation["rows"]:
        row = old[item["song"]]
        a_text = source_asr[row["song"]]["text"]
        b_text = asr[item["job_id"]]["text"]
        tokenize = lambda text: set(re.findall(r"[a-z']+", text.lower()))
        a, b = tokenize(a_text), tokenize(b_text)
        overlap = len(a & b) / len(a | b) if a | b else 0
        ratio = row["original_duration_b"] / generation.get("duration_seconds", 20)
        reasons = []
        if overlap < 0.6:
            reasons.append("low_unprompted_ASR_overlap")
        if min(len(a), len(b)) < 8:
            reasons.append("few_distinct_words")
        if not 0.85 <= ratio <= 1.15:
            reasons.append("large_duration_warp")
        if abs(row["pitch_shift"]) > 2:
            reasons.append("large_pitch_shift")
        rows.append({**row, "transcript_a": a_text, "transcript_b": b_text,
            "historical_transcript_a": row.get("transcript_a"),
            "historical_transcript_b": row.get("transcript_b"),
            "transcript_overlap": overlap, "target_duration_ratio": ratio,
            "eligible_auto_proxy": not reasons, "exclusion_reasons": reasons,
            "source_sha256": item["source_sha256"], "target_sha256": item["audio_sha256"],
            "target_genre_verified": False, "human_verified": False})
    eligible = [row for row in rows if row["eligible_auto_proxy"]]
    result = {"protocol": "complete_source_target_unprompted_ASR_v2", "total_pairs": len(rows),
        "eligible_auto_proxy": len(eligible), "eligible_by_original_split": dict(Counter(r["split"] for r in eligible)),
        "filters": {"ASR_unique_word_Jaccard_min": 0.6, "unique_words_min": 8,
                    "duration_ratio": [0.85, 1.15], "pitch_shift_abs_max": 2},
        "human_verified": 0, "target_genre_labels": 0, "pairs": rows,
        "limitations": ["Automatic filter is not aligned lyric ground truth.",
                        "Same-word overlap cannot establish sung order or melody equivalence."]}
    write_json(output / "data_audit.json", result)
    lines = ["# 完整配对数据核查", "", f"80/80 对独立原歌与翻唱 ASR 已完成。自动筛选可用候选 {len(eligible)} 对。",
        "人工核验与人工目标曲风标签均为 0。不能把未通过自动筛选的样本视为真实错误。", "",
        "| 歌曲 | 原分组 | 词集合重合 | 目标时长比例 | 音高调整 |", "|---|---|---:|---:|---:|"]
    for row in eligible:
        lines.append(f"| {row['song']} | {row['split']} | {row['transcript_overlap']:.3f} | "
                     f"{row['target_duration_ratio']:.3f} | {row['pitch_shift']} |")
    (output / "数据核查.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({key: result[key] for key in ("total_pairs", "eligible_auto_proxy", "eligible_by_original_split")}))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="store_true")
    args = parser.parse_args()
    summarize_smoke()
    if args.data:
        audit_data()
