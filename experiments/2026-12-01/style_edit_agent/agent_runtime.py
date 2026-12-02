"""Run model-selected tools with persistent observations and honest stopping states."""

import copy
import json
from pathlib import Path
import time

from agent_policy import decision_messages, validate_decision
from feedback import validate_report
from schema import fingerprint
from source_audio import audio_hash


class AgentRuntime:
    """Keep orchestration generic; the model selects analysis, edits or clarification."""

    def __init__(self, policy, state, tools, callbacks, state_path=None, trajectory_path=None):
        self.policy = policy
        self.state = copy.deepcopy(state)
        self.tools = tools
        self.callbacks = callbacks
        self.state_path = Path(state_path) if state_path else None
        self.trajectory_path = Path(trajectory_path) if trajectory_path else (
            self.state_path.with_suffix(".decisions.jsonl") if self.state_path else None)
        if {tool["name"] for tool in tools} != set(callbacks):
            raise ValueError("Every advertised tool must have a real implementation")
        self.state.setdefault("history", [])
        self.state.setdefault("observations", [])
        self.state.setdefault("decisions_used", 0)
        self.state.setdefault("max_decisions", 20)
        self.state.setdefault("generations_used", 0)
        self.state.setdefault("max_generations", 3)
        self.state.setdefault("status", "active")
        self.state.setdefault("complete_success", False)

    def save(self):
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.state_path.with_suffix(".partial")
            partial.write_text(json.dumps(self.state, ensure_ascii=False, indent=2))
            partial.replace(self.state_path)

    def available_tools(self):
        tools = copy.deepcopy(self.tools)
        if self.state["generations_used"] >= self.state["max_generations"]:
            tools = [tool for tool in tools if tool["name"] != "generate_edit"]
        # Expose only executable tools and exact current version IDs. This enforces
        # dependencies; it does not decide whether to inspect, revise or finish.
        if "song_id" in self.state and not self.state.get("current_plan"):
            tools = [tool for tool in tools if tool["name"] != "generate_edit"]
        ids = list(self.state.get("audio_versions", {}))
        if not ids:
            tools = [tool for tool in tools if tool["name"] not in {"measure_objective", "inspect_audio", "compare_versions"}]
        elif len(ids) < 2:
            tools = [tool for tool in tools if tool["name"] != "compare_versions"]
        for tool in tools:
            properties = tool.get("parameters", {}).get("properties", {})
            if "audio_id" in properties:
                properties["audio_id"]["enum"] = ["source"] + ids if tool["name"] == "transcribe_audio" else ids
            if "audio_ids" in properties:
                properties["audio_ids"]["items"]["enum"] = ids
        return tools

    def can_claim_success(self, audio_id):
        requirement = self.state.get("requirements")
        if requirement is None or audio_id not in self.state.get("audio_versions", {}):
            return False
        report = self.state.get("evaluation_reports", {}).get(audio_id)
        if report is None:
            return False
        validate_report(requirement, report)
        version = self.state["audio_versions"][audio_id]
        if report.get("audio_path") != version["path"]:
            return False
        if not version.get("sha256") or report.get("audio_sha256") != version["sha256"]:
            return False
        if audio_hash(version["path"]) != version["sha256"]:
            return False
        return all(check["status"] == "satisfied" for check in report["checks"])

    def step(self):
        """Make exactly one model decision and expose the resulting tool observation."""
        if self.state["status"] != "active":
            raise ValueError("Resume requires user input or an explicit session state change")
        if self.state["decisions_used"] >= self.state["max_decisions"]:
            self.state.update(status="decision_budget_exhausted", complete_success=False)
            self.save()
            return self.state
        available = self.available_tools()
        # Keep exact model inputs outside task memory to avoid recursive history growth.
        model_input = (self.policy.decision_input(copy.deepcopy(self.state), copy.deepcopy(available))
                       if hasattr(self.policy, "decision_input") else
                       {"messages": decision_messages(copy.deepcopy(self.state), copy.deepcopy(available)),
                        "invocation_format": "json_action"})
        decision_started = time.monotonic()
        try:
            decision, raw = self.policy.decide(copy.deepcopy(self.state), copy.deepcopy(available))
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
            self.state["decisions_used"] += 1
            entry = {"error": str(error), "decision_duration_seconds": time.monotonic() - decision_started}
            response = getattr(self.policy, "last_response", None)
            if response is not None:
                entry["model_response"] = response
            self.state["observations"].append({"error": str(error), "decision_failed": True})
            self.state["history"].append(entry)
            self.write_decision(model_input, entry)
            self.save()
            return self.state
        self.state["decisions_used"] += 1
        entry = {"decision": decision, "raw_output": raw,
                 "decision_duration_seconds": time.monotonic() - decision_started}
        try:
            validate_decision(decision, available)
            if decision["action"] == "ask_user":
                self.state.update(status="awaiting_user", pending_question=decision["message"])
            elif decision["action"] == "finish":
                args = decision["arguments"]
                audio_id = args["audio_id"]
                if audio_id is not None and audio_id not in self.state.get("audio_versions", {}):
                    raise ValueError("Agent selected an unknown audio version")
                success = self.can_claim_success(audio_id)
                if args["outcome"] == "satisfied" and not success:
                    raise ValueError("Agent claimed success without complete audio evidence")
                self.state.update(status="finished", selected_audio_id=audio_id,
                                  outcome=args["outcome"], complete_success=success,
                                  final_message=decision["message"])
            else:
                name = decision["tool"]
                before = copy.deepcopy(self.state)
                fixed = fingerprint(before["requirements"]) if before.get("requirements") else None
                try:
                    if name == "generate_edit":
                        self.state["generations_used"] += 1
                    observation = self.callbacks[name](decision["arguments"], self.state)
                    if fixed and fingerprint(self.state.get("requirements")) != fixed:
                        raise ValueError("Tool changed the user's acceptance requirements")
                    json.dumps(observation)
                    self.state["observations"].append({"tool": name, "result": observation})
                    entry["observation"] = observation
                except Exception:
                    charged = self.state["generations_used"]
                    self.state = before
                    self.state["generations_used"] = max(before["generations_used"], charged)
                    raise
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
            entry["error"] = str(error)
            self.state["observations"].append({"error": str(error), "action_failed": True})
        self.state["history"].append(entry)
        self.write_decision(model_input, entry)
        self.save()
        return self.state

    def write_decision(self, model_input, entry):
        """Persist exact inputs for both successful and invalid model decisions."""
        if self.trajectory_path:
            self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"schema_version": "agent_decision_record_v1",
                      "model_provenance": getattr(self.policy, "metadata", None),
                      "decision_index": self.state["decisions_used"],
                      **model_input, "entry": entry,
                      "status_after": self.state["status"],
                      "complete_success_after": self.state["complete_success"],
                      "review_status": "unreviewed"}
            with self.trajectory_path.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self):
        """Allow different task paths; stop for user input, a final result or budget."""
        while self.state["status"] == "active":
            self.step()
        return self.state
