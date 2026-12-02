"""Check audio report integrity without treating fixtures as listening evidence."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from audio_understanding import AudioUnderstanding
from prepare_pilot import requirements
import source_audio_test


class AudioReportTests(unittest.TestCase):
    def test_caption_keeps_details_unknown_and_uncalibrated(self):
        fixture = source_audio_test.SourceAudioTests("test_observations_enter_model_input")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        metadata = fixture.report
        for feature in metadata["features"].values():
            feature.update(status="not_analyzed", value=None, evidence=None)
        analyzer = object.__new__(AudioUnderstanding)
        analyzer.model_info = {"model_id": "synthetic-fixture", "revision": "synthetic-fixture"}
        raw = "Synthetic caption fixture only; this is not a real listening experiment."
        analyzer.request = lambda paths, prompt, **kwargs: {"raw_output": raw}
        with patch("audio_understanding.inspect_file", return_value=metadata):
            report = analyzer.describe(fixture.path)
        self.assertEqual(report["analyzer"]["scope"], "coarse_music_description")
        self.assertEqual(report["features"]["arrangement"]["value"], raw)
        self.assertTrue(all(feature["status"] == "not_analyzed"
                            for key, feature in report["features"].items() if key != "arrangement"))
        self.assertEqual(report["analyzer"]["calibration_status"], "uncalibrated")

    def test_uncalibrated_model_success_remains_insufficient_evidence(self):
        analyzer = object.__new__(AudioUnderstanding)
        analyzer.model_info = {"revision": "synthetic-fixture"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"synthetic audio bytes; not real listening")
            analyzer.request = lambda paths, prompt: {"parsed": {"checks": [
                {"id": "target_style", "judgement": "satisfied", "audible_basis": "synthetic fixture"},
                {"id": "lyrics", "judgement": "satisfied", "audible_basis": "synthetic fixture"}]}}
            report = analyzer.inspect(path, path, requirements("jazz", preserve=["lyrics"]))
            self.assertTrue(all(c["status"] == "insufficient_evidence" for c in report["checks"]))
            self.assertEqual(report["checks"][0]["evidence"]["model_judgement"], "satisfied")

    def test_missing_or_duplicate_audio_check_is_rejected(self):
        analyzer = object.__new__(AudioUnderstanding)
        analyzer.model_info = {"revision": "synthetic-fixture"}
        analyzer.request = lambda paths, prompt: {"parsed": {"checks": [
            {"id": "target_style", "judgement": "satisfied", "audible_basis": "synthetic fixture"},
            {"id": "target_style", "judgement": "satisfied", "audible_basis": "synthetic fixture"}]}}
        with self.assertRaises(ValueError):
            analyzer.inspect("unused", "unused", requirements("jazz", preserve=["lyrics"]))


if __name__ == "__main__":
    unittest.main()
