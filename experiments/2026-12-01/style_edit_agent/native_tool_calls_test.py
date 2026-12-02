"""Check strict protocol decoding and exact model-input logging with fixtures."""

import json
from pathlib import Path
import tempfile
import unittest

from agent_runtime import AgentRuntime
from native_tool_calls import input_for, parse, target_text


class NativeToolTests(unittest.TestCase):
    def setUp(self):
        self.tools = [{"name": "analyze_source", "description": "fixture only",
                       "parameters": {"type": "object", "properties": {}}}]

    def test_call_and_control_round_trip(self):
        call = parse('<tool_call>{"name":"analyze_source","arguments":{}}</tool_call>', self.tools)
        self.assertEqual(call["tool"], "analyze_source")
        self.assertEqual(parse(target_text(call), self.tools), call)
        question = {"action": "ask_user", "tool": None, "arguments": {}, "message": "Which style?"}
        self.assertEqual(parse(target_text(question), self.tools), question)
        finish = {"action": "finish", "tool": None,
                  "arguments": {"audio_id": None, "outcome": "unable"}, "message": "fixture only"}
        self.assertEqual(parse(target_text(finish), self.tools), finish)

    def test_invalid_actions_are_not_repaired(self):
        for raw in ('{"action":"analyze_source","tool":null}',
                    '<tool_call>{"name":"invented","arguments":{}}</tool_call>',
                    '<tool_call>{"name":"analyze_source","arguments":{}}</tool_call>extra',
                    '<tool_call>{"name":"analyze_source","arguments":{}}</tool_call>' * 2):
            with self.assertRaises(ValueError):
                parse(raw, self.tools)

    def test_native_prompt_and_signatures_are_saved_exactly(self):
        tools = self.tools

        class FixturePolicy:
            def decision_input(self, state, tools):
                return input_for(state, tools)

            def decide(self, state, tools):
                raw = '<tool_call>{"name":"ask_user","arguments":{"message":"Which style?"}}</tool_call>'
                return parse(raw, tools), raw

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            runtime = AgentRuntime(FixturePolicy(), {}, tools,
                                   {"analyze_source": lambda args, state: {}}, state_path=path)
            expected = runtime.policy.decision_input(runtime.state, runtime.available_tools())
            runtime.step()
            record = json.loads(path.with_suffix(".decisions.jsonl").read_text())
            self.assertEqual(record["messages"], expected["messages"])
            self.assertEqual(record["chat_template_tools"], expected["chat_template_tools"])
            self.assertEqual(record["invocation_format"], "qwen_native_tools")
            self.assertEqual(record["status_after"], "awaiting_user")


if __name__ == "__main__":
    unittest.main()
