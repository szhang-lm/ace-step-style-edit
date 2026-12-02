"""Measure semantic extraction separately from JSON formatting on held-out families."""

import argparse
import json
from pathlib import Path

from lm_policy import LanguagePolicy
from agent_policy import validate_decision
from planning import validate_plan
from schema import validate

HERE = Path(__file__).resolve().parent
ALIASES = {"mellow": "gentle", "soft drums": "light drums", "upright bass": "double bass"}


def canonical(value):
    """Normalize a small disclosed vocabulary; do not erase strength or negation errors."""
    if isinstance(value, list):
        return sorted(canonical(item) for item in value)
    if isinstance(value, str):
        text = value.replace("_", " ").lower().strip()
        return ALIASES.get(text, text)
    return value


def assess(predicted, target, payload):
    """Keep legal structure separate from task semantics and subjective audio quality."""
    if set(target) == {"requirements", "change_plan", "generator_input"}:
        validate_plan(predicted, payload["source_analysis"])
        fields = {key: canonical(predicted["requirements"][key]) == canonical(value)
                  for key, value in target["requirements"].items() if key != "clarification"}
        if target["requirements"]["action"] == "clarify":
            fields["clarification_present"] = bool(predicted["requirements"]["clarification"])
        return {"task": "source_aware_planning", "field_correct": fields,
                "all_fields_correct": all(fields.values()),
                "change_plan_format_valid": True,
                "caption_and_change_semantics": "requires_review; exact_text_is_not_an_accuracy_metric"}
    if set(target) == {"action", "tool", "arguments", "message"}:
        validate_decision(predicted, payload["available_tools"])
        fields = {key: predicted[key] == target[key] for key in ("action", "tool")}
        if predicted.get("tool") == "plan_edit" and target.get("tool") == "plan_edit":
            plan = validate_plan(predicted["arguments"]["plan"], payload["task_state"]["source_analysis"])
            wanted = target["arguments"]["plan"]["requirements"]
            fields.update({key: canonical(plan["requirements"][key]) == canonical(value)
                           for key, value in wanted.items() if key != "clarification"})
        else:
            fields["arguments_exact"] = predicted["arguments"] == target["arguments"]
        return {"task": "next_action", "field_correct": fields,
                "all_fields_correct": all(fields.values()),
                "behavior_correctness": "requires_execution_and_review; alternative_valid_actions_may_exist"}
    validate(predicted)
    fields = {key: canonical(predicted[key]) == canonical(value)
              for key, value in target.items() if key != "clarification"}
    if target["action"] == "clarify":
        fields["clarification_present"] = bool(predicted["clarification"])
    return {"task": "normalization", "field_correct": fields,
            "all_fields_correct": all(fields.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "data/seed_validation.jsonl")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new evaluation path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy = LanguagePolicy(adapter=args.adapter, device=args.device)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    results = []
    for row in rows:
        conversation = row["messages"][:-1]
        prompt = json.loads(conversation[-1]["content"])
        record = {"id": row["id"], "target": row["target"], "valid": False}
        try:
            if row.get("invocation_format") in {"qwen_native_tools", "qwen_native_feedback_tools"}:
                from native_tool_calls import parse
                raw = policy.generate_text(conversation, row["chat_template_tools"])
                predicted = parse(raw, prompt["available_tools"])
            else:
                predicted, raw = policy.generate_json(conversation)
            record.update(predicted=predicted, raw_output=raw)
            record.update(assess(predicted, row["target"], prompt), valid=True)
        except (ValueError, TypeError, KeyError) as error:
            record["error"] = str(error)
            record["model_response"] = getattr(policy, "last_response", None)
        results.append(record)
        temporary = args.output.with_suffix(".partial")
        temporary.write_text(json.dumps({"rows": results,
            "schema_valid_rate": sum(r["valid"] for r in results) / len(results),
            "all_fields_correct_rate": sum(r.get("all_fields_correct", False) for r in results) / len(results),
            "purpose": "heldout_text_task_evaluation; no_audio_effectiveness_claim",
            "labels_reviewed": all(r.get("review_status") == "human_confirmed" for r in rows[:len(results)]),
            "aliases": ALIASES}, ensure_ascii=False, indent=2))
        temporary.replace(args.output)
        print(row["id"], record["valid"], record.get("all_fields_correct", False), flush=True)


if __name__ == "__main__":
    main()
