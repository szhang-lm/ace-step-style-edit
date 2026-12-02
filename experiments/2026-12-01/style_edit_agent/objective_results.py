"""Keep archived coverage and add word errors that also count inserted text."""

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import re

from build_reports import merged_scores

HERE = Path(__file__).resolve().parent


def word_errors(reference, hypothesis):
    tokens = lambda text: re.findall(r"[a-z']+", text.lower())
    a, b = tokens(reference), tokens(hypothesis)
    if not a:
        raise ValueError("Empty reference")
    # Each cell stores minimum edit distance and (substitution, deletion, insertion).
    previous = [(j, 0, 0, j) for j in range(len(b) + 1)]
    for i, word in enumerate(a, 1):
        current = [(i, 0, i, 0)]
        for j, guessed in enumerate(b, 1):
            old = previous[j - 1]
            diagonal = old if word == guessed else (old[0] + 1, old[1] + 1, old[2], old[3])
            old = previous[j]
            deletion = (old[0] + 1, old[1], old[2] + 1, old[3])
            old = current[j - 1]
            insertion = (old[0] + 1, old[1], old[2], old[3] + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda item: item[0]))
        previous = current
    distance, substitutions, deletions, insertions = previous[-1]
    excess = sum((Counter(b) - Counter(a)).values())
    return {"word_error_rate": distance / len(a), "substitutions": substitutions,
            "deletions": deletions, "insertions": insertions,
            "reference_words": len(a), "hypothesis_words": len(b), "excess_word_count": excess}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "pilot")
    args = parser.parse_args()
    output = args.output_dir
    generation = json.loads((output / "generation.json").read_text())
    rows = generation["rows"]
    ids = {row["job_id"] for row in rows}
    acoustic = merged_scores(output, "acoustic_scores", ids)
    lyrics = merged_scores(output, "asr_scores", ids)
    results = [{**row, "coverage": lyrics[row["job_id"]]["coverage"],
                "asr_text": lyrics[row["job_id"]]["text"],
                **word_errors(row["lyrics"], lyrics[row["job_id"]]["text"]),
                **acoustic[row["job_id"]]} for row in rows]
    sources = {}
    for path in sorted(output.glob("source_asr_checks_shard*.json")):
        for song, check in json.loads(path.read_text()).items():
            if song in sources and sources[song]["text"] != check["text"]:
                raise ValueError("Inconsistent independent source transcription")
            sources[song] = {**check, **word_errors(check["reference"], check["text"])}
    report = {"protocol": generation.get("protocol", "objective_only_development_pilot"), "rows": results, "sources": sources,
              "limits": [f"{len({row['song'] for row in rows})} songs, {len({row['seed'] for row in rows})} seeds; no final-test claim.",
                         "Historical ASR references are not human verified.",
                         "CLAP and mixed-audio chroma are uncalibrated proxies.",
                         "Automatic comparison is not subjective listening or precise melody verification."]}
    (output / "objective_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    fields = ["song", "request_id", "arm", "coverage", "word_error_rate", "insertions", "deletions",
              "substitutions", "genre_score", "genre_gain", "genre_margin", "chroma_similarity",
              "chroma_identity_margin", "actual_nfe", "actual_cover_steps", "seed"]
    with (output / "objective_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    is_pilot = generation.get("protocol") == "style_edit_agent_action_pilot_v1"
    introduction = ["本轮 2 首开发集歌曲 × 2 个要求 × 4 个方案，共 16 条；未做主观试听。",
             "A：原始中文、原歌条件 6 步；B：英文规范描述、6 步；C：同一英文描述、4 步；D：同一英文描述、8 步。",
             "每组均按 A、B、C、D 排列。仅验证执行参数，不是训练后 Agent 效果。"] if is_pilot else [
             f"原歌初始化补充对照共 {len(rows)} 条；未做主观试听。",
             "noise_setting 是 ACE 的 cover_noise_strength 配置值；分别改变实际起始状态与生成步数，不是等步数比较。",
             "原歌比例是原歌 VAE 潜变量的初始插值系数，不是混入音频波形的比例。",
             "original_condition_6/8 表示从首轮原歌条件配置 0.8/1.0 延续；截断后实际参与步数以 CSV 为准。",
             "该实验用于定位歌词保留与曲风改变的权衡，不是训练后 Agent 效果。"]
    if generation.get("protocol") == "official_runtime_feedback_candidates_v2":
        introduction = [f"干净官方执行配置的反馈候选，共 {len(rows)} 条。用于训练及开发，不是最终测试。",
            "每组按 A/B/C/D：纯噪声 source_medium、cover_noise_strength 0.2/0.4/0.6。",
            "固定 API 默认 shift=1、默认 DCW、无原歌音色参考。实际生成评估次数以 CSV 为准。",
            "这些参数不等于旧 shift=3 的原歌潜变量百分比；也不是波形混音比例。"]
    lines = ["# 客观实验结果", "", *introduction, "",
             "歌词覆盖率越高越好；词错误率越低越好，计入漏词、错词和多出的词。曲风提升为编辑后 CLAP 目标曲风分数减原歌分数。",
             "色度相似度仅为整段音乐内容的辅助指标，不能证明主唱旋律保留。", "",
             "| 歌曲 | 要求 | 方案 | 歌词覆盖率 | 词错误率 | 多出词 | 漏词 | 曲风提升 | 曲风领先其他风格 | 色度相似度 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        request = {"gentle_jazz": "轻柔爵士", "powerful_rock": "有力量的摇滚",
                   "jazz": "爵士", "rock": "摇滚"}.get(row["request_id"], row["request_id"])
        lines.append(f"| {row['song']} | {request} | {row['arm']} | {row['coverage']:.1%} | "
                     f"{row['word_error_rate']:.1%} | {row['insertions']} | {row['deletions']} | "
                     f"{row['genre_gain']:+.4f} | {row['genre_margin']:+.4f} | {row['chroma_similarity']:.4f} |")
    lines += ["", "原歌独立 ASR 对照："]
    for song, row in sources.items():
        lines.append(f"- {song}：覆盖率 {row['coverage']:.1%}，词错误率 {row['word_error_rate']:.1%}。")
    lines += ["", "历史参考歌词与唱歌 ASR 尚未人工核验，分数可能受识别误差影响；CLAP 未校准。只报告客观测量和相对变化，不据此声称全部要求合格。"]
    (output / "客观实验结果.md").write_text("\n".join(lines) + "\n")
    print(f"complete_objective_results={len(results)}; subjective_reviews=0")


if __name__ == "__main__":
    main()
