"""Check source report provenance, uncertainty and the pre-planning audio requirement."""

import copy
import tempfile
from pathlib import Path
import unittest

from schema import messages
from source_audio import FEATURES, audio_hash, validate_source_report
from planning import planning_messages, validate_plan
from prepare_pilot import requirements


class SourceAudioTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source.wav"
        self.path.write_bytes(b"test audio bytes for provenance")
        self.report = {"schema_version": "source_audio_report_v1",
            "source_path": str(self.path), "source_sha256": audio_hash(self.path),
            "duration_seconds": 20.0, "analysis_status": "audio_understanding_report",
            "analyzer": {"name": "unit_test_fixture", "method": "human_listening",
                         "audio_input_used": True},
            "features": {key: {"status": "not_analyzed", "value": None, "evidence": None}
                         for key in FEATURES}, "segments": []}
        self.report["features"]["rhythm"] = {"status": "observed", "value": "prominent drums",
                                             "evidence": "synthetic unit-test fixture only"}

    def test_observations_enter_model_input(self):
        conversation = messages("鼓轻一点", source_analysis=self.report)
        self.assertIn('"source_analysis"', conversation[-1]["content"])
        self.assertIn("prominent drums", conversation[-1]["content"])

    def test_metadata_cannot_claim_audio_understanding(self):
        report = copy.deepcopy(self.report)
        report["analysis_status"] = "metadata_only"
        with self.assertRaises(ValueError):
            validate_source_report(report, require_understanding=True)
        report["analysis_status"] = "audio_understanding_report"
        report["analyzer"]["audio_input_used"] = False
        with self.assertRaises(ValueError):
            messages("改成爵士", source_analysis=report)

    def test_wrong_or_changed_audio_is_rejected(self):
        other = Path(self.directory.name) / "other.wav"
        other.write_bytes(b"other audio")
        with self.assertRaises(ValueError):
            validate_source_report(self.report, source=other)
        self.path.write_bytes(b"changed source")
        with self.assertRaises(ValueError):
            validate_source_report(self.report)

    def test_unknown_features_cannot_contain_invented_values(self):
        self.report["features"]["style"]["value"] = "jazz"
        with self.assertRaises(ValueError):
            validate_source_report(self.report)

    def test_explicit_rejection_cannot_be_reused_for_planning(self):
        self.report["accepted_for_planning"] = False
        with self.assertRaisesRegex(ValueError, "explicitly rejected"):
            planning_messages("改成爵士", self.report)

    def test_placeholder_or_wrong_audio_evidence_is_rejected(self):
        feature = self.report["features"]["rhythm"]
        feature["evidence"] = {"audible_basis": "audible basis"}
        with self.assertRaisesRegex(ValueError, "placeholder"):
            validate_source_report(self.report)
        feature["evidence"] = {"audible_basis": "synthetic fixture only", "audio_sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "another audio"):
            validate_source_report(self.report)

    def test_temporal_claims_require_evidence_and_bounds(self):
        self.report["segments"] = [{"start_seconds": 18.0, "end_seconds": 25.0,
                                    "evidence": "test fixture"}]
        with self.assertRaises(ValueError):
            validate_source_report(self.report)

    def valid_plan(self):
        return {"requirements": requirements("jazz", rhythm=["restrained drums"],
                                              preserve=["lyrics", "main_melody"]),
                "change_plan": [
                    {"feature": "rhythm", "current": "prominent drums", "target": "restrained drums",
                     "operation": "change"},
                    {"feature": "lyrics", "current": None, "target": "original lyrics", "operation": "preserve"},
                    {"feature": "main_melody", "current": None, "target": "original melody", "operation": "preserve"}],
                "generator_input": {"caption": "Vocal jazz with restrained drums. Retain the main melody."}}

    def test_planning_inputs_and_valid_output(self):
        conversation = planning_messages("改成爵士，鼓轻一点，歌词主旋律保留", self.report)
        self.assertIn("source_analysis", conversation[-1]["content"])
        validate_plan(self.valid_plan(), self.report)

    def test_planning_cannot_invent_current_audio(self):
        plan = self.valid_plan()
        plan["change_plan"][0]["current"] = "brushed drums"
        with self.assertRaises(ValueError):
            validate_plan(plan, self.report)

    def test_planning_cannot_change_protected_content(self):
        plan = self.valid_plan()
        plan["change_plan"][1]["operation"] = "change"
        with self.assertRaises(ValueError):
            validate_plan(plan, self.report)

    def test_planning_rejects_missing_preservation_and_illegal_parameters(self):
        plan = self.valid_plan()
        plan["change_plan"].pop()
        with self.assertRaises(ValueError):
            validate_plan(plan, self.report)
        plan = self.valid_plan()
        plan["generator_input"]["drum_volume"] = 0.1
        with self.assertRaises(ValueError):
            validate_plan(plan, self.report)


if __name__ == "__main__":
    unittest.main()
