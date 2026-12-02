"""Verify official configuration isolation and legacy reproducibility."""

import json
from pathlib import Path
import unittest

from executor import HERE, ROOT, make_row
from prepare_pilot import requirements
from song_edit_tools import SongEditTools


class OfficialExecutorTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "ACE-Step-1.5/experiments/data/covers80_dynamic/manifest_asr.json"
        self.record = next(r for r in json.loads(path.read_text())["pairs"] if r["song"] == "Time")
        self.req = requirements("jazz", preserve=["lyrics", "main_melody"])

    def test_official_uses_pinned_defaults_and_traces_actual_schedule(self):
        row = make_row(self.req, self.record, 1, execution_backend="official")
        self.assertIsNone(row["reference_audio"])
        self.assertIsNone(row["dcw_enabled"])
        self.assertEqual(row["shift"], 1.0)
        self.assertEqual(row["steps"], 8)
        self.assertNotIn("expected_nfe", row)
        self.assertEqual(row["lyrics"], self.record["transcript_a"])

    def test_legacy_default_and_original_profile_remain_reproducible(self):
        legacy = make_row(self.req, self.record, 1)
        self.assertEqual(legacy["reference_audio"], legacy["source"])
        self.assertEqual(legacy["shift"], 3.0)
        self.assertFalse(legacy["dcw_enabled"])
        official = make_row(self.req, self.record, 1, "original_start_50pct", execution_backend="official")
        self.assertEqual(official["cover_noise_strength"], 0.6)
        self.assertNotEqual(legacy["job_id"], official["job_id"])

    def test_official_tool_does_not_advertise_legacy_latent_percentages(self):
        tools = SongEditTools(self.record, HERE, None, 0, execution_backend="official")
        text = next(t["description"] for t in tools.definitions() if t["name"] == "generate_edit")
        self.assertIn("shift=1", text)
        self.assertNotIn("16.7%", text)
        with self.assertRaises(ValueError):
            make_row(self.req, self.record, 1, execution_backend="unknown")


if __name__ == "__main__":
    unittest.main()
