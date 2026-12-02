"""Export only finished real Agent sessions and matched-call baseline measurements."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    names = ["Time_feedback_v4_objective", "The_Boxer_feedback_v4_objective", "Time_rock_feedback_v4_objective"]
    baseline = json.loads((HERE / "equal_budget_baseline_v1/objective_results.json").read_text())["rows"]
    results = []
    for name in names:
        path = HERE / "data/sessions" / name / "state.json"
        state = json.loads(path.read_text())
        if state["status"] != "finished":
            raise ValueError(f"Session is not finished: {name}")
        measured = state.get("objective_reports", {})
        selected = measured.get(state.get("selected_audio_id"))
        if selected is None:
            raise ValueError(f"Selected audio was not measured: {name}")
        matching = [row for row in baseline if row["song"] == state["song_id"]
                    and row["genre"] == state["requirements"]["target_style"]
                    and int(row["arm"]) <= state["generations_used"]]
        results.append({"session": name, "song": state["song_id"], "target": state["requirements"]["target_style"],
                        "decisions": state["decisions_used"], "generation_calls": state["generations_used"],
                        "selected_audio_id": state["selected_audio_id"], "outcome": state["outcome"],
                        "complete_success": state["complete_success"], "versions": measured,
                        "selected_metrics": selected, "same_call_budget_baseline": matching,
                        "errors": [entry["error"] for entry in state["history"] if entry.get("error")]})
    output = HERE / "training"
    (output / "latest_real_agent_comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    lines = ["# 最新真实Agent客观实验", "", "三个开发任务，模型实际选择工具；全部使用独立ASR和按音频哈希固定裁剪的CLAP。无主观试听。",
             "最多3次生成；固定方案只取与Agent相同调用次数的前N个结果。不同配置的实际生成步数不同，不称等NFE。", "",
             "| 任务 | 决策次数 | 生成次数 | 选择结果 | 歌词覆盖率 | 词错误率 | 目标曲风增益 |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for row in results:
        metric = row["selected_metrics"]
        lines.append(f"| {row['song']} / {row['target']} | {row['decisions']} | {row['generation_calls']} | "
                     f"{row['outcome']} | {metric['coverage']:.1%} | {metric['word_error_rate']:.1%} | {metric['genre_gain']:+.4f} |")
    lines += ["", "实际版本与同调用预算的固定方案：", "",
              "| 任务 | 方法/版本 | 歌词覆盖 | 曲风增益 |", "|---|---|---:|---:|"]
    for row in results:
        for i, metric in enumerate(row["versions"].values(), 1):
            lines.append(f"| {row['song']} / {row['target']} | Agent {i} | {metric['coverage']:.1%} | {metric['genre_gain']:+.4f} |")
        for metric in row["same_call_budget_baseline"]:
            lines.append(f"| {row['song']} / {row['target']} | 固定方案 {metric['arm']} | {metric['coverage']:.1%} | {metric['genre_gain']:+.4f} |")
    lines += ["", "歌词覆盖改善不能代替目标曲风满足；全部结果是partial，主旋律与每项配器要求尚未核验。",
              "这里只验证自主工具循环和客观权衡；三个开发任务不支持总体效果或统计显著性结论。"]
    (output / "最新Agent客观对照.md").write_text("\n".join(lines) + "\n")
    print(f"completed_real_agent_tasks={len(results)}")


if __name__ == "__main__":
    main()
