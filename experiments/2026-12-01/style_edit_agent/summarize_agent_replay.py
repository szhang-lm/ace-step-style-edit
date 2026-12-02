"""Summarize complete cached policy conditions alongside matched fixed selections."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from objective_preferences import preferred, style_guarded_preferred

HERE = Path(__file__).resolve().parent
BASE = HERE / "agent_official_v2"


def main():
    """Require every condition and mark missing selected/observed results as failures."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=BASE / "replay")
    args = parser.parse_args()
    output = args.output_dir
    plan = json.loads((output / "plan.json").read_text())
    rows = []
    evidence = json.loads((BASE / "candidates/objective_results.json").read_text())["rows"]
    for task in plan["tasks"]:
        path = output / "sessions" / task["task_id"] / "state.json"
        state = json.loads(path.read_text())
        if state["status"] == "active":
            raise ValueError(f"Replay not complete: {task['task_id']}")
        selected = state.get("selected_audio_id")
        candidates = [r for r in evidence if r["song"] == task["song"] and r["genre"] == task["genre"]]
        actual = next((r for r in candidates if r["job_id"] == selected), None)
        measured = selected in state.get("objective_reports", {})
        valid_selected = state["status"] == "finished" and actual is not None and measured
        rows.append({**task, "status": state["status"], "generations_used": state["generations_used"],
            "decisions_used": state["decisions_used"], "valid_measured_selection": valid_selected,
            "selected_audio_id": selected, "coverage": actual["coverage"] if valid_selected else None,
            "genre_gain": actual["genre_gain"] if valid_selected else None,
            "source_initial_coverage": next(r["coverage"] for r in candidates if r["arm"] == "A"),
            "source_initial_genre_gain": next(r["genre_gain"] for r in candidates if r["arm"] == "A"),
            "failed_actions": sum(bool(h.get("error")) for h in state["history"]),
            "repeated_generate_profiles": state["generations_used"] - len(state["audio_versions"]),
            "scope": "offline_cached_feedback_policy"})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["variant"], row["budget"])].append(row)
    summary = []
    for (variant, budget), group in sorted(grouped.items()):
        valid = [r for r in group if r["valid_measured_selection"]]
        summary.append({"variant": variant, "budget": budget, "tasks": len(group),
            "selection_rate": len(valid) / len(group),
            "coverage": mean(r["coverage"] for r in valid) if valid else None,
            "genre_gain": mean(r["genre_gain"] for r in valid) if valid else None,
            "generation_calls": mean(r["generations_used"] for r in group),
            "failed_actions": sum(r["failed_actions"] for r in group),
            "repeat_generations": sum(r["repeated_generate_profiles"] for r in group),
            "style_regression_rate_among_selected": sum(r["genre_gain"] < 0 for r in valid) / len(valid) if valid else None})
    fixed = []
    for song in ["Time", "The_Boxer"]:
        for genre in ["jazz", "rock"]:
            pool = sorted([r for r in evidence if r["song"] == song and r["genre"] == genre], key=lambda r: r["arm"])
            for budget in [1, 2, 3]:
                for rule, choose in [("fixed_rank", preferred), ("fixed_style_guard", style_guarded_preferred)]:
                    candidate = choose(pool[:budget])
                    fixed.append({"song": song, "genre": genre, "budget": budget, "rule": rule,
                        "coverage": candidate["coverage"], "genre_gain": candidate["genre_gain"],
                        "selected_audio_id": candidate["job_id"], "scope": "cached_fixed_profiles_A_B_C_order"})
    result = {"protocol": plan["protocol"], "rows": rows, "summary": summary, "fixed_comparisons": fixed,
        "limits": ["Only two development songs; not final-test or end-to-end generation evidence.",
                   "Prompted fixed-plan feedback interface; not initial planning evaluation.",
                   "Unavailable selections retained as failures, score means use valid measured selections.",
                   "Cached candidates share a seed, repeats still count as generation calls."]}
    path = output / "summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    lines = ["# Agent 缓存决策消融", "", f"{len(rows)} 个条件：2 首开发歌曲 × 2 个曲风 × 3 个预算 × {len({r['variant'] for r in rows})} 个策略。",
        "这里模型实际做决策，音频和分数复用已执行候选；单独评反馈策略，不冒充实时重新生成。", "",
        "| 策略 | 预算 | 有效实测选择率 | 歌词覆盖均值 | 曲风增益均值 | 失败动作 | 重复生成 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    labels = {"base": "未训练模型", "planning": "只训规划", "rank": "旧选择规则反馈训练",
              "guard": "限制曲风倒退的反馈训练", "guard_no_history": "新策略隐藏历史", "guard_no_scores": "新策略隐藏指标"}
    for row in summary:
        coverage = f"{row['coverage']:.1%}" if row["coverage"] is not None else "无有效选择"
        gain = f"{row['genre_gain']:+.4f}" if row["genre_gain"] is not None else "—"
        lines.append(f"| {labels[row['variant']]} | {row['budget']} | {row['selection_rate']:.1%} | {coverage} | "
                     f"{gain} | {row['failed_actions']} | {row['repeat_generations']} |")
    (output / "决策消融.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"completed_conditions": len(rows), "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
