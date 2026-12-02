"""Summarize official-runtime real agents and fixed observed candidate selection."""

import json
from pathlib import Path

from objective_preferences import preferred, style_guarded_preferred

HERE = Path(__file__).resolve().parent
BASE = HERE / "agent_official_v2"


def main():
    """Preserve all real scores; do not equate lyric retention with edit success."""
    sessions = []
    for path in sorted((BASE / "sessions").glob("*/state.json")):
        state = json.loads(path.read_text())
        if state.get("status") == "active":
            continue
        versions = state.get("audio_versions", {})
        reports = state.get("objective_reports", {})
        measured = []
        for audio_id, version in versions.items():
            if audio_id not in reports:
                continue
            generation = json.loads(Path(version["result_path"]).read_text())
            measured.append({**reports[audio_id], "profile": version["profile"],
                             "actual_nfe": generation["actual_nfe"], "seed": version["seed"]})
        sessions.append({"session": str(path.parent), "song": state["song_id"], "user_text": state["user_text"],
            "status": state["status"], "generations": state["generations_used"], "decisions": state["decisions_used"],
            "generation_budget": state["max_generations"], "complete_success": state["complete_success"],
            "metrics": measured, "tools": [h.get("decision", {}).get("tool") for h in state["history"]],
            "errors": [h["error"] for h in state["history"] if h.get("error")],
            "final_action": state["history"][-1].get("decision") if state["history"] else None,
            "legacy_rule_selected": preferred(measured)["job_id"] if measured else None,
            "style_guard_selected": style_guarded_preferred(measured)["job_id"] if measured else None})
    result = {"protocol": "real_official_runtime_agents_v2", "sessions": sessions,
        "scope": "development_only; shared source reports; objective proxies; no_subjective_reviews"}
    (BASE / "real_agent_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    lines = ["# Agent：官方执行配置实测", "",
        "逐次保留真实生成、测量和动作；歌词与曲风分开报告。尚未逐项音乐要求核验的结果只记 partial。", "",
        "| 会话 | 版本 | 执行配置 | 歌词覆盖率 | 曲风增益 | 实际生成评估次数 |", "|---|---:|---|---:|---:|---:|"]
    for row in sessions:
        for i, metric in enumerate(row["metrics"], 1):
            lines.append(f"| {Path(row['session']).name} | {i} | {metric['profile']} | {metric['coverage']:.1%} | "
                         f"{metric['genre_gain']:+.4f} | {metric['actual_nfe']} |")
    (BASE / "Agent实测.md").write_text("\n".join(lines) + "\n")
    print(f"summarized {len(sessions)} real sessions")


if __name__ == "__main__":
    main()
