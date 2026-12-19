"""Regression and denominator checks for the pilot audit."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_judge_metrics import PILOT, build, first_choices, score, threshold_p
from alpacafarm_rl.data import HumanPair


class JudgeAuditTests(unittest.TestCase):
    def test_explicit_tie_is_an_error_but_missing_is_excluded_from_both_scores(self):
        pairs = [
            HumanPair("0", "a", "Same", "Size", 3, 1),
            HumanPair("1", "b", "Short", "Much longer", 4, 0),
            HumanPair("2", "c", "Much longer", "Short", 4, 0),
        ]
        row = score(pairs, {"0": 1, "1": None, "2": 0})
        self.assertEqual(row["coverage"], 2 / 3)
        self.assertEqual((row["errors"], row["length_errors"]), (1, 1))
        self.assertEqual(
            (row["judge_only_correct"], row["length_only_correct"]), (1, 1)
        )
        self.assertEqual(row["length_ties"], 1)
        self.assertEqual(row["mcnemar_p"], 1)

    def test_incomplete_or_corrupt_records_cannot_change_results_silently(self):
        pairs = [HumanPair("1a", "a", "one", "two", 4, 0)]
        row = dict(
            pair_id="1a",
            mode="base",
            human_majority=1,
            presented_swapped=True,
            choice_presented=2,
            choice_aligned=1,
        )
        self.assertEqual(first_choices([row], pairs), {"1a": 1})
        for rows in (
            [],
            [row, row],
            [dict(row, choice_aligned=2)],
            [dict(row, choice_aligned=True)],
        ):
            with self.assertRaises(ValueError):
                first_choices(rows, pairs)

    def test_exact_threshold_test(self):
        self.assertAlmostEqual(threshold_p(0, 3), 0.7**3)
        self.assertAlmostEqual(threshold_p(1, 2), 1 - 0.3**2)

    def test_frozen_panel(self):
        main, secondary = build()
        rows = {r["model"]: r for r in main}
        self.assertEqual(len(rows), 14)  # Original CPU pilot plus 13 panel entries.
        self.assertEqual(rows[PILOT]["errors"], 71)
        self.assertIsNone(rows[PILOT]["mcnemar_p_holm"])
        self.assertEqual(rows["Qwen3 4B"]["errors"], 70)
        self.assertEqual(rows["gpt-6-luna"]["valid"], 199)
        self.assertEqual(
            {key for key, row in rows.items() if row["pilot_point_criteria"]},
            {"GigaChat-3-Ultra", "gpt-5.6-luna"},
        )
        ultra = rows["GigaChat-3-Ultra"]
        self.assertEqual((ultra["errors"], ultra["length_errors"]), (46, 81))
        self.assertAlmostEqual(ultra["mcnemar_p_holm"], 0.00133375257)
        self.assertAlmostEqual(ultra["threshold_p_holm"], 0.21930206157)
        self.assertEqual(
            {
                r["subset"]: r["errors"]
                for r in secondary
                if r["model"] == "GigaChat-3-Ultra"
            },
            {"one_per_instruction": 44, "unequal_words": 42, "4:0": 14, "3:1": 32},
        )


if __name__ == "__main__":
    unittest.main()
