"""Test requirement integrity, unsupported execution, and truthful feedback handling."""

import copy
import json
from pathlib import Path
import unittest

from executor import caption_for, make_row
from feedback import recommend, validate_report
from prepare_pilot import requirements
from schema import fingerprint, validate

HERE = Path(__file__).resolve().parent


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.requirements = requirements("jazz", preserve=["lyrics", "main_melody"])
        self.report = {"requirements_sha256": fingerprint(self.requirements), "checks": [
            {"id": key, "status": "insufficient_evidence", "evidence": "pending calibration"}
            for key in ("target_style", "lyrics", "main_melody")]}

    def test_negation_and_preservation_survive_execution(self):
        semantic = requirements("jazz", avoid=["heavy drums"], preserve=["lyrics"])
        caption = caption_for(semantic)
        self.assertIn("avoid heavy drums", caption)
        self.assertIn("retain original lyrics", caption)

    def test_unsupported_and_unresolved_requests_cannot_execute(self):
        semantic = requirements(None, clarification="Which genre?")
        with self.assertRaises(ValueError):
            caption_for(semantic)
        semantic = copy.deepcopy(self.requirements)
        semantic["strength"] = 0.932
        with self.assertRaises(ValueError):
            validate(semantic)

    def test_feedback_cannot_change_requirements_or_skip_one(self):
        self.report["requirements_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            validate_report(self.requirements, self.report)
        self.report["requirements_sha256"] = fingerprint(self.requirements)
        self.report["checks"].pop()
        with self.assertRaises(ValueError):
            validate_report(self.requirements, self.report)

    def test_unknown_checks_cannot_pass(self):
        result = recommend(self.requirements, self.report, "source_medium", 1)
        self.assertFalse(result["complete_success"])
        self.assertEqual(result["action"], "stop")

    def test_duplicate_checks_and_nontext_values_are_rejected(self):
        self.report["checks"].append(self.report["checks"][0])
        with self.assertRaises(ValueError):
            validate_report(self.requirements, self.report)
        semantic = copy.deepcopy(self.requirements)
        semantic["avoid"] = [{"invalid": True}]
        with self.assertRaises(ValueError):
            validate(semantic)

    def test_failed_lyrics_propose_action_and_budget_stops(self):
        self.report["checks"][1]["status"] = "unsatisfied"
        result = recommend(self.requirements, self.report, "source_medium", 1)
        self.assertEqual(result["profile"], "source_strong")
        self.assertEqual(recommend(self.requirements, self.report, "source_medium", 3)["action"], "stop")

    def test_pilot_order_and_equal_generation_budget(self):
        rows = json.loads((HERE / "pilot_plan.json").read_text())["rows"]
        self.assertEqual(len(rows), 16)
        for start in range(0, len(rows), 4):
            group = rows[start:start + 4]
            self.assertEqual([r["arm"] for r in group], list("ABCD"))
            self.assertEqual({r["expected_nfe"] for r in group}, {8})
            self.assertEqual(len({r["requirements_sha256"] for r in group}), 1)
            self.assertEqual(len({r["source_sha256"] for r in group}), 1)


if __name__ == "__main__":
    unittest.main()
