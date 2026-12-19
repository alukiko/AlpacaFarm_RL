"""Check paired analysis with fixed examples and missing decisions."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpacafarm_rl.trial_stats import paired, summarize


def row(key, choice, mode="base", *, majority=1, group="4:0", reversed_base=False):
    swapped = reversed_base != (mode == "swap")
    return {
        "pair_id": key,
        "mode": mode,
        "choice_aligned": choice,
        "choice_presented": 3 - choice if swapped and choice is not None else choice,
        "presented_swapped": swapped,
        "human_majority": majority,
        "group": group,
    }


class TrialStatsTests(unittest.TestCase):
    def test_flip_counts_use_text_identity_and_presented_position(self):
        rows = [
            row("a", 1),
            row("b", 1, reversed_base=True),
            row("c", 2),
            row("d", 2, majority=2, group="3:1"),
            row("d", 2, "swap", majority=2, group="3:1"),
            row("c", 2, "swap"),
            row("b", 2, "swap", reversed_base=True),
            row("a", 2, "swap"),
            row("c", 1, "repeat"),
        ]
        result = summarize(rows)
        self.assertEqual(result["base"]["agreement"], 0.75)
        self.assertEqual(result["groups"]["4:0"]["matches"], 2)
        self.assertEqual(result["groups"]["3:1"]["agreement"], 1.0)
        swap = result["swap"]
        self.assertEqual((swap["first_on_flip"], swap["second_on_flip"]), (1, 1))
        self.assertEqual((swap["base_matches"], swap["matches"]), (3, 1))
        self.assertEqual(swap["flip_rate"], 0.5)
        self.assertEqual(swap["stable"], 2)
        self.assertEqual(swap["stable_agreement"], 0.5)
        self.assertEqual(result["repeat"]["flip_rate"], 1.0)
        self.assertIsNone(result["repeat"]["stable_agreement"])

    def test_missing_and_invalid_records_have_distinct_denominators(self):
        rows = [
            row("a", None),
            row("b", 1),
            row("c", 1),
            row("d", 2),
            row("a", 2, "swap"),
            row("b", None, "swap"),
            row("c", 1, "swap"),
            row("e", 1, "swap"),
        ]
        result = summarize(rows)
        self.assertEqual(result["base"]["invalid"], 1)
        self.assertEqual(result["base"]["coverage"], 0.75)
        self.assertEqual(result["base"]["agreement"], 2 / 3)
        swap = result["swap"]
        self.assertEqual((swap["total"], swap["invalid"], swap["n"]), (3, 2, 1))
        self.assertEqual((swap["base_only"], swap["probe_only"]), (1, 1))
        self.assertEqual(swap["coverage"], 1 / 3)
        self.assertEqual(swap["consistency"], 1)
        self.assertIsNone(result["repeat"]["flip_rate"])
        self.assertIsNone(result["groups"]["3:1"]["wilson_95"])

    def test_reject_broken_alignment_duplicates_and_inconsistent_metadata(self):
        for bad in [
            row("a", 2),
            row("a", 1, "swap", reversed_base=True),
            row("a", 1, "repeat", reversed_base=True),
            row("a", 1, "repeat", majority=2),
            {**row("a", 1, "swap"), "choice_presented": 1},
            {**row("a", 1, "swap"), "choice_aligned": None},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize([bad, row("a", 1)])
        with self.assertRaises(ValueError):
            paired([row("a", 1)], [row("a", 1, group="3:1")])

    def test_paired_uses_only_valid_common_base_pairs_and_resamples_together(self):
        left = [row(key, 1) for key in "abcde"] + [row("a", 2, "repeat")]
        right = [row(key, 2) for key in "cba"] + [row("d", None), row("z", 1)]
        result = paired(left, right)
        self.assertEqual(result["n"], 3)
        self.assertEqual((result["a_only"], result["b_only"]), (3, 0))
        self.assertEqual(result["delta"], 1)
        self.assertEqual(result["mcnemar_p"], 0.25)
        self.assertEqual(result["bootstrap_95"], [1, 1])
        right.append(row("e", 1))
        self.assertEqual(paired(left, right), paired(left[::-1], right[::-1]))
        self.assertEqual(paired(right, left)["delta"], -0.75)
        self.assertEqual(paired(left, left)["mcnemar_p"], 1)
        empty = paired(left, [row("x", 1)])
        for key in ("delta", "bootstrap_95", "mcnemar_p"):
            self.assertIsNone(empty[key])


if __name__ == "__main__":
    unittest.main()
