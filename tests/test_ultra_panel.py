"""Offline checks for the joint comparison of 13 judges."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gpt_ballots as gpt
from alpacafarm_rl.data import HumanPair
from alpacafarm_rl.trial_stats import summarize
from analyze_panel import NAMES, holm, majority, read_runs
from run_trials import GIGA, GIGA_MODELS, sample


class PanelTests(unittest.TestCase):
    def test_complete_panel_and_missing_decisions(self):
        pairs = sample()
        runs, paths = read_runs(pairs)
        self.assertEqual(len(set(NAMES.values())), 13)
        self.assertEqual(set(runs), set(NAMES))
        self.assertEqual(len(set(paths)), 23)  # 5 GPT judges × 3 sessions + 8 logs.
        self.assertEqual(sum(map(len, runs.values())), 6750)
        missing = {
            (key, r["mode"], r["pair_id"])
            for key, rows in runs.items()
            for r in rows if r["choice_aligned"] is None
        }
        self.assertEqual(
            missing, {("luna6", "base", pairs[81].pair_id), ("light", "swap", pairs[54].pair_id)}
        )

    def test_ultra_does_not_change_the_original_panel(self):
        self.assertEqual(
            GIGA,
            {
                "light": "GigaChat-3-Lightning",
                "g2": "GigaChat-2",
                "pro": "GigaChat-3-Pro",
            },
        )
        self.assertEqual(GIGA_MODELS, {**GIGA, "ultra": "GigaChat-3-Ultra"})

    def test_missing_marker_is_opt_in_and_preserves_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ballot.txt"
            path.write_text("01 1?21212121\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                gpt.read_choices(path, 10)
            self.assertEqual(
                gpt.read_choices(path, 10, allow_missing=True),
                [1, None, 2, 1, 2, 1, 2, 1, 2, 1],
            )
            path.write_text("01 1021212121\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                gpt.read_choices(path, 10, allow_missing=True)

    def test_missing_choice_stays_missing_after_alignment(self):
        pair = HumanPair("1a", "Task", "A", "B", 3, 1)
        base = gpt.align(pair, "base", None)
        self.assertTrue(base["presented_swapped"])
        self.assertIsNone(base["choice_aligned"])
        stats = summarize([base, gpt.align(pair, "swap", 1)])
        self.assertEqual((stats["base"]["total"], stats["base"]["n"]), (1, 0))
        self.assertEqual((stats["swap"]["invalid"], stats["swap"]["n"]), (1, 0))

    def test_vote_requires_three_matching_texts_even_with_abstentions(self):
        for choices, expected in (
            ([1, 2, 1, 2, 1], 1),
            ([2, None, 1, 2, 2], 2),
            ([1, 2, 2, 1, None], None),
            ([1, None, 1, 2, None], None),
            ([None] * 5, None),
        ):
            with self.subTest(choices=choices):
                self.assertEqual(majority(choices), expected)

    def test_holm_preserves_input_order_and_bounds(self):
        # Sorted, scaled p-values are .03, .10, .084, .09, 1.6, .9.
        adjusted = holm([0.8, 0.021, 0.005, 0.9, 0.02, 0.03])
        expected = [1.0, 0.10, 0.03, 1.0, 0.10, 0.10]
        for actual, target in zip(adjusted, expected, strict=True):
            self.assertAlmostEqual(actual, target)


if __name__ == "__main__":
    unittest.main()
