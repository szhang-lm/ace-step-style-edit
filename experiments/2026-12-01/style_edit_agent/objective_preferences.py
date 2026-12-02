"""Disclosed objective policy: use measured Pareto comparisons, never certify success."""

def dominates(left, right):
    values = [(left["coverage"], right["coverage"]), (left["genre_gain"], right["genre_gain"])]
    return all(a >= b for a, b in values) and any(a > b for a, b in values)


def preferred(records):
    if not records:
        raise ValueError("No measured candidates")
    frontier = [r for r in records if not any(dominates(other, r) for other in records)]
    # Equal rank weighting is an explicit automatic teaching preference, not human utility.
    def rank_score(row):
        return sum(sum(other[key] < row[key] for other in records) for key in ["coverage", "genre_gain"])
    return max(frontier, key=lambda row: (rank_score(row), row["coverage"], row["genre_gain"], row["job_id"]))


def style_guarded_preferred(records):
    """Avoid selecting style-regressing candidates when an improving one is observed.

    Zero means positive change relative to the source in the CLAP proxy, not a
    calibrated style-success threshold. The old rule remains an explicit ablation.
    """
    if not records:
        raise ValueError("No measured candidates")
    improving = [row for row in records if row["genre_gain"] >= 0]
    if improving:
        return preferred(improving)
    return max(records, key=lambda row: (row["genre_gain"], row["coverage"], row["job_id"]))


def teaching_decision(state, candidates, version="measured_alternative_v2"):
    choose = style_guarded_preferred if version == "measured_style_guard_v3" else preferred
    versions = state["audio_versions"]
    measured = state.get("objective_reports", {})
    pending = [key for key in versions if key not in measured]
    if pending:
        return {"action": "tool_call", "tool": "measure_objective",
                "arguments": {"audio_id": pending[-1]}, "message": "先测量实际候选，比较歌词和目标曲风指标。"}
    if state.get("comparison_observed"):
        best = choose(list(measured.values()))
        return {"action": "finish", "tool": None,
                "arguments": {"audio_id": best["job_id"], "outcome": "partial"},
                "message": "按客观指标选择已生成版本；逐项音乐要求尚未核验。"}
    if len(measured) >= 2:
        return {"action": "tool_call", "tool": "compare_versions",
                "arguments": {"audio_ids": list(measured)}, "message": "比较真实版本的歌词保留和曲风变化。"}
    current = list(measured.values())[0]
    alternatives = [row for row in candidates if row["job_id"] not in versions]
    if version == "oracle_preference_v1":
        best = preferred([current] + alternatives)
        if best["job_id"] == current["job_id"]:
            return {"action": "finish", "tool": None,
                    "arguments": {"audio_id": current["job_id"], "outcome": "partial"},
                    "message": "保留已测量版本并报告限制。"}
        return {"action": "tool_call", "tool": "generate_edit",
                "arguments": {"profile": best["execution_profile"]}, "message": "尝试候选配置。"}
    if version not in {"measured_alternative_v2", "measured_style_guard_v3"}:
        raise ValueError("Unknown objective teaching rule")
    if not alternatives or state.get("generations_used", 0) >= state.get("max_generations", 3):
        return {"action": "finish", "tool": None,
                "arguments": {"audio_id": current["job_id"], "outcome": "partial"},
                "message": "可用编辑预算或动作库已用完，保留实测结果并报告限制。"}
    # A single uncalibrated candidate cannot establish that no useful revision exists.
    # Teach one measured alternative, then choose between actually observed versions.
    best = choose(alternatives)
    return {"action": "tool_call", "tool": "generate_edit",
            "arguments": {"profile": best["execution_profile"]},
            "message": "尝试在开发动作库中改善歌词与曲风权衡的生成配置。"}
