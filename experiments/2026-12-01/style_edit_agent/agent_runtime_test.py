"""Verify adaptive tool dispatch and evidence rules using explicit policy fixtures."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agent_runtime import AgentRuntime
from prepare_pilot import requirements
from schema import fingerprint
from source_audio import audio_hash
from agent_policy import decision_messages


def action(name, arguments=None):
    return {"action": "tool_call", "tool": name, "arguments": arguments or {},
            "message": "unit test action"}


class TestPolicy:
    """Synthetic test decisions; this is not evidence of learned agent performance."""

    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.inputs = []

    def decide(self, state, tools):
        self.inputs.append((state, tools))
        return next(self.decisions), "synthetic test decision"


class RuntimeTests(unittest.TestCase):
    def runtime(self, decisions, callbacks=None, state=None):
        callbacks = callbacks or {}
        return AgentRuntime(TestPolicy(decisions), state or {},
                            [{"name": name} for name in callbacks], callbacks)

    def test_different_tasks_can_choose_different_tool_paths(self):
        def analyze(args, state):
            return {"requested_feature": args["feature"]}
        ask = {"action": "ask_user", "tool": None, "arguments": {}, "message": "Which instrument?"}
        first = self.runtime([action("analyze", {"feature": "instruments"}), ask], {"analyze": analyze})
        second = self.runtime([ask], {"analyze": analyze})
        first.run()
        second.run()
        self.assertEqual(len(first.state["history"]), 2)
        self.assertEqual(len(second.state["history"]), 1)
        self.assertEqual(first.state["status"], "awaiting_user")
        self.assertEqual(first.policy.inputs[1][0]["observations"][0]["result"],
                         {"requested_feature": "instruments"})

    def test_tool_failure_is_observed_before_next_model_decision(self):
        def fail(args, state):
            raise RuntimeError("audio model unavailable")
        ask = {"action": "ask_user", "tool": None, "arguments": {}, "message": "Need a reference?"}
        runtime = self.runtime([action("analyze_source"), ask], {"analyze_source": fail})
        runtime.run()
        self.assertIn("audio model unavailable", runtime.policy.inputs[1][0]["observations"][0]["error"])

    def test_success_requires_matching_complete_audio_checks(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        audio = Path(directory.name) / "v1.wav"
        audio.write_bytes(b"synthetic audio fixture; no real audio experiment")
        digest = audio_hash(audio)
        req = requirements("jazz", preserve=["lyrics"])
        state = {"requirements": req, "audio_versions": {"v1": {"path": str(audio), "sha256": digest}},
                 "evaluation_reports": {"v1": {"audio_path": str(audio), "audio_sha256": digest,
                     "requirements_sha256": fingerprint(req), "checks": [
                         {"id": "target_style", "status": "satisfied", "evidence": "test fixture"},
                         {"id": "lyrics", "status": "insufficient_evidence", "evidence": "test fixture"}]}}}
        finish = {"action": "finish", "tool": None,
                  "arguments": {"audio_id": "v1", "outcome": "satisfied"}, "message": "All met"}
        runtime = self.runtime([finish], state=state)
        runtime.step()
        self.assertFalse(runtime.state["complete_success"])
        self.assertIn("error", runtime.state["history"][-1])
        state["evaluation_reports"]["v1"]["checks"][1]["status"] = "satisfied"
        runtime = self.runtime([finish], state=state)
        runtime.run()
        self.assertTrue(runtime.state["complete_success"])
        audio.write_bytes(b"changed since the successful evaluation")
        runtime = self.runtime([finish], state=state)
        runtime.step()
        self.assertFalse(runtime.state["complete_success"])
        self.assertIn("error", runtime.state["history"][-1])

    def test_tool_cannot_relax_user_requirements(self):
        def mutate(args, state):
            state["requirements"]["preserve"] = []
            return {"result": "changed"}
        req = requirements("jazz", preserve=["lyrics"])
        runtime = self.runtime([action("revise_plan")], {"revise_plan": mutate}, {"requirements": req})
        runtime.step()
        self.assertEqual(runtime.state["requirements"], req)
        self.assertIn("error", runtime.state["history"][-1])

    def test_generation_budget_hides_generation_tool(self):
        runtime = self.runtime([], {"generate_edit": lambda args, state: None},
                               {"generations_used": 3, "max_generations": 3})
        self.assertEqual(runtime.available_tools(), [])

    def test_failed_generation_still_counts_as_a_call(self):
        def fail(args, state):
            raise RuntimeError("generation failed")
        runtime = self.runtime([action("generate_edit")], {"generate_edit": fail})
        runtime.step()
        self.assertEqual(runtime.state["generations_used"], 1)

    def test_only_implemented_tools_are_advertised(self):
        with self.assertRaises(ValueError):
            AgentRuntime(None, {}, [{"name": "analyze_source"}], {})

    def test_decision_budget_stops_without_success_claim(self):
        runtime = self.runtime([], state={"decisions_used": 20, "max_decisions": 20})
        runtime.run()
        self.assertEqual(runtime.state["status"], "decision_budget_exhausted")
        self.assertFalse(runtime.state["complete_success"])

    def test_invalid_model_output_is_observed_and_charged_to_decision_budget(self):
        class InvalidPolicy:
            def decide(self, state, tools):
                raise ValueError("Invalid JSON model output")
        runtime = AgentRuntime(InvalidPolicy(), {"max_decisions": 2}, [], {})
        runtime.run()
        self.assertEqual(runtime.state["decisions_used"], 2)
        self.assertEqual(runtime.state["status"], "decision_budget_exhausted")
        self.assertTrue(runtime.state["observations"][0]["decision_failed"])
        self.assertFalse(runtime.state["complete_success"])

    def test_decision_log_preserves_inputs_and_observations_without_recursive_memory(self):
        def analyze(args, state):
            state["source_ready"] = True
            return {"audio_observation": "actual callback result in test fixture"}
        ask = {"action": "ask_user", "tool": None, "arguments": {}, "message": "Which style?"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            runtime = AgentRuntime(TestPolicy([action("analyze_source"), ask]), {},
                [{"name": "analyze_source"}], {"analyze_source": analyze}, state_path=path)
            runtime.run()
            records = [json.loads(line) for line in path.with_suffix(".decisions.jsonl").read_text().splitlines()]
            first = json.loads(records[0]["messages"][1]["content"])["task_state"]
            second = json.loads(records[1]["messages"][1]["content"])["task_state"]
            self.assertNotIn("source_ready", first)
            self.assertTrue(second["source_ready"])
            self.assertEqual(second["observations"][0]["result"], records[0]["entry"]["observation"])
            self.assertNotIn("messages", second["history"][0])
            self.assertEqual(records[1]["status_after"], "awaiting_user")
            self.assertEqual(records[0]["review_status"], "unreviewed")

    def test_decision_context_keeps_observations_without_duplicate_raw_outputs(self):
        state = {"history": [{"decision": action("analyze_source"), "raw_output": "long raw fixture",
                              "observation": {"value": "same observation"}, "error": "fixture error"}],
                 "observations": [{"tool": "analyze_source", "result": {"value": "actual fixture result"}}]}
        view = json.loads(decision_messages(state, [])[1]["content"])["task_state"]
        self.assertEqual(view["observations"], state["observations"])
        self.assertIn("decision", view["history"][0])
        self.assertIn("error", view["history"][0])
        self.assertNotIn("raw_output", view["history"][0])
        self.assertNotIn("observation", view["history"][0])
        self.assertIn("raw_output", state["history"][0])


if __name__ == "__main__":
    unittest.main()
