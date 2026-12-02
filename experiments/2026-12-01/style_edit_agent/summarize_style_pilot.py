"""Summarize matched song-holdout audio and training evidence without success labels."""

import csv
import json
from pathlib import Path
from statistics import mean, median

from build_reports import merged_scores
from objective_results import word_errors

HERE = Path(__file__).resolve().parent


def main():
    """Require complete paired measurements before reporting method comparisons."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "style_module_v1/pilot_v2/generation")
    parser.add_argument("--full-windows", action="store_true")
    parser.add_argument("--neutral-control", type=Path,
                        help="Optional complete empty-caption generation directory, using identical seeds.")
    args = parser.parse_args()
    output = args.output_dir
    plan = json.loads((output / "generation.json").read_text())
    ids = {row["job_id"] for row in plan["rows"]}
    acoustic = merged_scores(output, "acoustic_full_windows" if args.full_windows else "acoustic_scores", ids)
    lyrics = merged_scores(output, "asr_scores", ids)
    rows = [{**row, **acoustic[row["job_id"]], "coverage": lyrics[row["job_id"]]["coverage"],
             "asr_text": lyrics[row["job_id"]]["text"],
             **word_errors(row["lyrics"], lyrics[row["job_id"]]["text"])} for row in plan["rows"]]
    rows.sort(key=lambda r: (r["original_song"], r["direction"], r["arm"], r["seed"]))
    fields = ["original_song", "direction", "arm", "seed", "coverage", "word_error_rate",
              "reference_similarity", "reference_gain", "reference_margin", "chroma_similarity", "actual_nfe"]
    csv_filename = "objective_full_windows.csv" if args.full_windows else "objective_results.csv"
    with (output / csv_filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    two_stage = plan["protocol"] == "two_stage_representation_ACE_joint_development_v1"
    arms = list(plan["arm_descriptions"]) if two_stage else sorted({row["arm"] for row in rows})
    summary = {arm: {field: mean(r[field] for r in rows if r["arm"] == arm)
               for field in fields[4:]} for arm in arms}
    per_song = {song: {arm: {field: mean(r[field] for r in rows if r["original_song"] == song and r["arm"] == arm)
                for field in fields[4:]} for arm in arms} for song in sorted({r["original_song"] for r in rows})}
    matched = {}
    for row in rows:
        matched.setdefault((row["original_song"], row["direction"], row["seed"]), {})[row["arm"]] = row
    delta = plan["protocol"] == "reference_delta_matched_ablation_v2"
    ablation = plan["protocol"] == "module_strength_and_reference_ablation_v2"
    text_audio = plan["protocol"] == "matched_text_audio_reference_development_v1"
    comparisons = ([("joint_lora_minus_same_adapter_frozen", "joint_adapter_lora", "joint_adapter_frozen"),
                    ("joint_lora_minus_pretrained_frozen", "joint_adapter_lora", "pretrained_frozen"),
                    ("joint_lora_minus_official_detailed", "joint_adapter_lora", "official_detailed")]
                   if two_stage else [("B_minus_A", "B", "A"), ("D_minus_B", "D", "B"), ("D_minus_C", "D", "C")]
                   if text_audio else [("B_minus_A", "B", "A"), ("B_minus_C", "B", "C"), ("B_minus_D", "B", "D")] if delta else
                  [("C_minus_A", "C", "A"), ("C_minus_E", "C", "E"), ("C_minus_F", "C", "F")]
                   if ablation else [("E_minus_C", "E", "C"), ("D_minus_A", "D", "A"), ("E_minus_B", "E", "B")])
    effects = {comparison: {field: mean(group[left][field] - group[right][field] for group in matched.values())
        for field in ["coverage", "word_error_rate", "reference_similarity", "reference_gain"]}
        for comparison, left, right in comparisons}
    result = {"protocol": plan["protocol"], "rows": rows, "summary": summary,
        "per_song": per_song, "matched_effects": effects, "independent_songs": len(per_song),
        "limits": ["Two development songs held out from these new adapters; not a final clean test.",
                   "Automatic ASR and no human lyric or style verification.",
                   "CLAP reference similarity may reflect singer, content and recording as well as style.",
                   "Bidirectional clips and random seeds are not additional independent songs."]}
    if text_audio or two_stage:
        quality_base = output.parent.parent if two_stage else output.parent
        result["text_baseline_quality"] = json.loads((quality_base / "text_baseline_quality.json").read_text())
        result["limits"].append("Automatic text descriptions have cross-model disagreements and zero human verification; not a competent-text final comparison.")
        result["median_word_error_rate"] = {
            arm: median(r["word_error_rate"] for r in rows if r["arm"] == arm) for arm in arms}
        result["asr_rows_over_100_percent_word_error"] = [
            {k: r[k] for k in ("job_id", "original_song", "direction", "arm", "seed", "word_error_rate",
                              "reference_words", "hypothesis_words", "asr_text", "wav")}
            for r in rows if r["word_error_rate"] > 1]
    result_filename = "objective_full_windows.json" if args.full_windows else "objective_results.json"
    (output / result_filename).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    labels = {"A": "官方原版，无参考", "B": "官方自带参考功能", "C": "独立训练，仅生成器微调",
              "D": "独立训练，仅风格模块", "E": "独立训练，模块与生成器微调"}
    if ablation:
        labels = {"A": "模块强度 0", "B": "模块强度 0.5", "C": "模块强度 1（复用主对照）",
                  "D": "模块强度 1.5", "E": "参考潜变量置零", "F": "不同歌曲参考（曲风未标注）"}
    if delta:
        labels = {"A": "参考差分模块，强度 0", "B": "参考差分模块，正确参考",
                  "C": "参考差分模块，参考置零", "D": "参考差分模块，不同歌曲参考"}
    if text_audio or two_stage:
        labels = plan["arm_descriptions"]
    lines = ["# 表征预训练与ACE联合训练对照" if two_stage else "# 文本与音频风格对照" if text_audio else "# 五组独立训练与验证音频对照", "",
        f"5 首歌训练、2 首歌验证；每首两个编辑方向、每方向两个种子，共 {len(rows)} 条。各输出实际 8 次生成评估。",
        "使用固定 64 步最终权重，同数据、同训练预算。没有人工曲风标签，测目标参考相似度，不冒充纯曲风准确率。", "",
        "| 顺序 | 方法 | 歌词覆盖率 | 词错误率 | 目标参考相似度 | 相对原歌增益 | 色度相似度 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for arm in arms:
        row = summary[arm]
        lines.append(f"| {arm} | {labels[arm]} | {row['coverage']:.1%} | {row['word_error_rate']:.1%} | "
                     f"{row['reference_similarity']:.4f} | {row['reference_gain']:+.4f} | {row['chroma_similarity']:.4f} |")
    comparison = "joint_lora_minus_same_adapter_frozen" if two_stage else "D_minus_C" if text_audio else "B_minus_D" if delta else "C_minus_F" if ablation else "E_minus_C"
    lines += ["", ("同一联合训练后的适配器，开启ACE LoRA减关闭LoRA的匹配均值：" if two_stage else "音频适配器减文字适配器的匹配均值：" if text_audio else
                    "正确参考减不同歌曲参考的匹配均值：" if ablation or delta else "联合训练减仅微调的匹配均值："), "",
        f"- 歌词覆盖率：{effects[comparison]['coverage']:+.2%}。",
        f"- 目标参考相似度：{effects[comparison]['reference_similarity']:+.4f}。", "",
        "只有两个独立验证歌曲，不能将均值差直接归纳为稳定泛化。参考条件既包含风格也可能包含人声/录音特征，需要错配、移除及不同歌曲参考消融。"]
    if two_stage:
        base = output.parent.parent
        pretraining = json.loads((base / "representation_pretraining/training_result.json").read_text())
        joint = json.loads((base / "training/representation_joint_v1/training_result.json").read_text())
        result["representation_pretraining"] = {k: pretraining[k] for k in ("steps", "world_size", "ACE_loaded", "style_labels", "scope")}
        result["joint_training"] = {k: joint[k] for k in ("steps", "world_size", "adapter_trainable_parameters", "decoder_trainable_parameters", "lora_target_modules", "training_context")}
        lines += ["", "## 两阶段各自验证什么", "",
                  "第一阶段独立训练适配器160步：保留冻结MERT统计，使用同录音非重叠窗口匹配与特征重建；ACE不参与。没有可信曲风标签，不能称为曲风表征验证。",
                  f"第二阶段联合训练64步：适配器{joint['adapter_trainable_parameters']:,}参数＋ACE交叉注意力LoRA {joint['decoder_trainable_parameters']:,}参数。保留第一阶段信息重建约束。",
                  "所有生成固定原歌条件参与全8步，与训练cover context保持一致；不能直接和上一轮cover strength=0.8的表比较。两个开关组使用同一适配器权重、同输入/种子，只切换ACE LoRA。", "",
                  "## 按独立歌曲检查", "",
                  "| 歌曲 | 方法 | 歌词覆盖率 | 目标参考相似度 |",
                  "|---|---|---:|---:|"]
        for song, values in per_song.items():
            for arm in arms:
                value = values[arm]
                lines.append(f"| {song} | {labels[arm]} | {value['coverage']:.1%} | {value['reference_similarity']:.4f} |")
        lines += ["", "## 完整匹配差值", "",
                  "| 比较 | 歌词覆盖差（百分点） | 参考相似度差 |",
                  "|---|---:|---:|"]
        for name, left, right in comparisons:
            e = effects[name]
            lines.append(f"| {labels[left]} − {labels[right]} | {100 * e['coverage']:+.2f} | {e['reference_similarity']:+.4f} |")
        lines += ["", "该轮只检查两阶段接入与ACE读取新条件的初步信号。单独预训练尚未证明曲风表征；需异曲同曲风标签、错配/关闭参考对照及仅LoRA基线，不能把普通微调收益归因于音频风格。", "",
                  "自动曲风描述有跨模型分歧、人工核准0，两个开发验证歌曲不承担最终论文结论。E继续暂缓。"]
        (output / result_filename).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if text_audio:
        lines += ["", "## 本轮能支持的判断", "",
                  "| 匹配比较 | 歌词覆盖率差（百分点） | 目标参考相似度差 |",
                  "|---|---:|---:|"]
        comparison_labels = {"B_minus_A": "B − A：详细文字减简短文字",
                             "D_minus_B": "D − B：音频适配器减官方详细文字",
                             "D_minus_C": "D − C：音频适配器减文字适配器"}
        for name, _, _ in comparisons:
            effect = effects[name]
            lines.append(f"| {comparison_labels[name]} | {100 * effect['coverage']:+.2f} | {effect['reference_similarity']:+.4f} |")
        lines += ["", "本轮D相对C的参考匹配度较高，但D仍低于B；C/D歌词覆盖都很低。这组结果不足以证明音频模块优于官方详细文字，也不能单独归因于文字表征不足。", "",
                  "## 按独立歌曲检查", "",
                  "| 验证歌 | 方法 | 歌词覆盖率 | 目标参考相似度 |",
                  "|---|---|---:|---:|"]
        for song, song_arms in per_song.items():
            for arm in arms:
                score = song_arms[arm]
                lines.append(f"| {song} | {arm} | {score['coverage']:.1%} | {score['reference_similarity']:.4f} |")
        lines += ["", "## 评分与描述限制", "",
                  "词错误率包括额外识别的词，因此可超过100%；不截断原始识别结果或删除异常样本。各组词错误率中位数：" +
                  "、".join(f"{arm} {result['median_word_error_rate'][arm]:.1%}" for arm in arms) + "。"]
        for row in result["asr_rows_over_100_percent_word_error"]:
            lines.append(f"- {row['original_song']} / {row['direction']} / {row['arm']} / 种子{row['seed']}：参考{row['reference_words']}词，识别{row['hypothesis_words']}词，词错误率{row['word_error_rate']:.1%}；需复核识别器是否重复幻觉，当前不据此判断真实演唱重复。")
        lines += ["", "自动整首曲风描述人工核准为0，部分属性与另一模型的片段描述冲突。当前A/B不是已审核的充分文字基线，不能作为论文最终结论。",
                  "E（详细文字＋参考音频）暂缓。先用空曲风文字、不加适配器的真实生成对照定位影响，再核准描述并复核异常ASR，随后决定训练改进。"]
    filename = "整段分窗客观对照.md" if args.full_windows else "参考差分模块对照.md" if delta else "参考与强度消融.md" if ablation else "五组客观对照.md"
    (output / filename).write_text("\n".join(lines) + "\n")
    if args.neutral_control:
        if not text_audio or not args.full_windows:
            raise ValueError("Empty-caption diagnosis requires the full-window text/audio protocol")
        control = args.neutral_control
        neutral_plan = json.loads((control / "generation.json").read_text())
        neutral_ids = {r["job_id"] for r in neutral_plan["rows"]}
        neutral_acoustic = merged_scores(control, "acoustic_full_windows", neutral_ids)
        neutral_asr = merged_scores(control, "asr_scores", neutral_ids)
        neutral_rows = [{**r, **neutral_acoustic[r["job_id"]],
                         "coverage": neutral_asr[r["job_id"]]["coverage"],
                         "asr_text": neutral_asr[r["job_id"]]["text"],
                         **word_errors(r["lyrics"], neutral_asr[r["job_id"]]["text"])}
                        for r in neutral_plan["rows"]]
        neutral_rows.sort(key=lambda r: (r["original_song"], r["direction"], r["seed"]))
        control_keys = {(r["original_song"], r["direction"], r["seed"]) for r in neutral_rows}
        if control_keys != set(matched) or len(control_keys) != len(neutral_rows):
            raise ValueError("Empty-caption comparison has missing or duplicate matched conditions")
        for r in neutral_rows:
            for main_row in matched[(r["original_song"], r["direction"], r["seed"])].values():
                for key in ("source", "lyrics", "seed", "duration_requested", "steps", "shift",
                            "audio_cover_strength", "cover_noise_strength", "reference_audio", "target_style_reference"):
                    if r[key] != main_row[key]:
                        raise ValueError(f"Empty-caption control differs in {key}")
            if r["caption"] != "" or r["actual_nfe"] != 8:
                raise ValueError("Empty-caption control has changed text or compute")
        neutral_summary = {field: mean(r[field] for r in neutral_rows) for field in fields[4:]}
        neutral_effects = {arm: {field: mean(
            matched[(r["original_song"], r["direction"], r["seed"])][arm][field] - r[field]
            for r in neutral_rows) for field in ("coverage", "reference_similarity", "word_error_rate")}
            for arm in arms}
        diagnosis = {"protocol": neutral_plan["protocol"], "rows": neutral_rows,
                     "summary": neutral_summary, "main_arm_minus_neutral": neutral_effects,
                     "independent_songs": len(per_song), "limits": result["limits"]}
        (control / "objective_full_windows.json").write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2))
        neutral_lines = ["# 空曲风文字对照", "",
                         "同两首验证歌、双向、双种子，共8条；复用官方ACE，曲风文字为空，不加任何适配器。每条实际8次decoder。", "",
                         "| 方法 | 歌词覆盖率 | 目标参考相似度 |",
                         "|---|---:|---:|"]
        for arm in arms:
            s = summary[arm]
            neutral_lines.append(f"| {arm} {labels[arm]} | {s['coverage']:.1%} | {s['reference_similarity']:.4f} |")
        neutral_lines += [f"| 空曲风文字、不加适配器 | {neutral_summary['coverage']:.1%} | {neutral_summary['reference_similarity']:.4f} |", "",
                          "| 相对空文字对照 | 歌词覆盖率差（百分点） | 参考相似度差 |",
                          "|---|---:|---:|"]
        for arm in ("C", "D"):
            e = neutral_effects[arm]
            neutral_lines.append(f"| {arm} − 空文字对照 | {100 * e['coverage']:+.2f} | {e['reference_similarity']:+.4f} |")
        neutral_lines += ["", "该对照用于区分清空曲风文字和新增适配器条件的影响。分数仍是自动识别与参考相似度，尚未证明纯曲风控制；两首开发验证歌不承担最终泛化结论。E继续暂缓。"]
        if all(neutral_effects[arm]["coverage"] < 0 for arm in ("C", "D")):
            neutral_lines += ["", f"本轮空文字对照覆盖率{neutral_summary['coverage']:.1%}，C/D分别{summary['C']['coverage']:.1%}/{summary['D']['coverage']:.1%}；因此清空曲风文字本身不足以解释适配器组的下降。当前问题集中在适配器输出和训练方式，尚未区分随机新增条件、条件压缩、监督不匹配各自的影响。下一步先检验初始化适配器和训练后适配器，再决定条件注入或训练损失的改动。"]
        (control / "空文字对照.md").write_text("\n".join(neutral_lines) + "\n")
        with (output / filename).open("a") as handle:
            handle.write("\n## 空曲风文字对照已完成\n\n")
            handle.write(f"同种子8条官方空文字对照：歌词覆盖率{neutral_summary['coverage']:.1%}，目标参考相似度{neutral_summary['reference_similarity']:.4f}。C/D相对它歌词覆盖分别变化{100 * neutral_effects['C']['coverage']:+.2f}/{100 * neutral_effects['D']['coverage']:+.2f}个百分点。清空文字本身不足以解释适配器组大幅下降；下一步定位适配器输出和训练方式。\n\n")
            handle.write("详见 [空文字对照](../neutral_caption_control/generation/空文字对照.md)。E继续暂缓。\n")
        print(json.dumps({"neutral_audio": len(neutral_rows), "neutral_summary": neutral_summary,
                          "main_arm_minus_neutral": neutral_effects}, ensure_ascii=False))
    print(json.dumps({"completed_audio": len(rows), "summary": summary, "matched_effects": effects}, ensure_ascii=False))


if __name__ == "__main__":
    main()
