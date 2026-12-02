"""Keep objective selection changes explicit and regression-tested."""

import unittest

from objective_preferences import preferred, style_guarded_preferred, teaching_decision


class PreferenceTests(unittest.TestCase):
    def test_old_tradeoff_and_style_guard_are_distinct(self):
        a = {"job_id": "a", "coverage": .3, "genre_gain": .2}
        b = {"job_id": "b", "coverage": .8, "genre_gain": -.05}
        self.assertEqual(preferred([a, b]), b)
        self.assertEqual(style_guarded_preferred([a, b]), a)

    def test_no_positive_change_uses_least_style_regression(self):
        a = {"job_id": "a", "coverage": .3, "genre_gain": -.01}
        b = {"job_id": "b", "coverage": .9, "genre_gain": -.1}
        self.assertEqual(style_guarded_preferred([a, b]), a)
        with self.assertRaises(ValueError):
            style_guarded_preferred([])

    def test_pending_measurement_precedes_finish(self):
        row = {"job_id": "a", "coverage": .3, "genre_gain": .2}
        state = {"audio_versions": {"a": {}, "b": {}}, "objective_reports": {"a": row},
                 "comparison_observed": True}
        decision = teaching_decision(state, [], "measured_style_guard_v3")
        self.assertEqual(decision["tool"], "measure_objective")
        self.assertEqual(decision["arguments"], {"audio_id": "b"})


if __name__ == "__main__":
    unittest.main()
