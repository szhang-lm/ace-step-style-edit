"""Use evidence reports without treating audio proxies as verified satisfaction."""

from schema import fingerprint

STATUSES = {"satisfied", "unsatisfied", "insufficient_evidence"}


def validate_report(requirements, report):
    """Check that every judgement refers to the fixed requirement version."""
    if report["requirements_sha256"] != fingerprint(requirements):
        raise ValueError("Feedback was computed against different requirements")
    for item in report["checks"]:
        if item["status"] not in STATUSES or not item.get("evidence"):
            raise ValueError("Every judgement needs an evidence record")
    required = {"target_style"}
    required.update(requirements["preserve"])
    for field in ("style_attributes", "instrument_preferences", "rhythm_preferences", "avoid"):
        required.update(f"{field}:{i}" for i in range(len(requirements[field])))
    actual = [item["id"] for item in report["checks"]]
    if set(actual) != required or len(actual) != len(required):
        raise ValueError("Feedback does not cover the fixed acceptance checklist")
    return report


def recommend(requirements, report, current_profile, round_number, max_rounds=3):
    """Provide an explicit untrained baseline, never a fabricated learned controller."""
    validate_report(requirements, report)
    checks = {item["id"]: item["status"] for item in report["checks"]}
    if all(status == "satisfied" for status in checks.values()):
        return {"action": "stop", "reason": "all_checks_satisfied"}
    if round_number >= max_rounds:
        return {"action": "stop", "reason": "generation_budget_exhausted",
                "complete_success": False}
    if checks.get("lyrics") == "unsatisfied" and current_profile != "source_strong":
        return {"action": "edit", "profile": "source_strong",
                "extra_caption": "retain complete original lyrics without omissions",
                "reason": "lyric_check_failed"}
    if checks["target_style"] == "unsatisfied" and current_profile != "source_weak":
        return {"action": "edit", "profile": "source_weak", "extra_caption": "",
                "reason": "target_style_check_failed"}
    return {"action": "stop", "reason": "needs_better_evidence_or_human_review",
            "complete_success": False}
