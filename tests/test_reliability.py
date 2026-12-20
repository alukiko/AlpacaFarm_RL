"""Offline tests for the two-order reliability tables."""

import csv
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_reliability import PANEL, build, error_auc


class ReliabilityTests(unittest.TestCase):
    def test_binary_auc_and_weights(self):
        wrong = [True, True, False, False]
        self.assertEqual(error_auc(wrong, wrong), 1)
        self.assertEqual(error_auc(wrong, [not x for x in wrong]), 0)
        self.assertEqual(error_auc(wrong, [False] * 4), 0.5)
        # Sensitivity 3/4, specificity 1/2.
        self.assertEqual(
            error_auc(wrong, [True, False, True, False], [3, 1, 1, 1]), 0.625
        )
        self.assertIsNone(error_auc([True], [False]))
        self.assertIsNone(error_auc(wrong, wrong, [1, 1, 0, 0]))
        for weights in ([1], [-1, 1], [1, float("nan")]):
            with self.assertRaises(ValueError):
                error_auc([True, False], [True, False], weights)

    def test_frozen_panel(self):
        rows, summaries = build()
        self.assertEqual(len(rows), 39)
        models = {r["model"]: r for r in rows if r["group"] == "all"}
        with (PANEL / "judges.csv").open(encoding="utf-8-sig", newline="") as stream:
            for expected in csv.DictReader(stream):
                r = models[expected["model"]]
                self.assertEqual(r["n_ab"], int(expected["base_eligible"]))
                self.assertEqual(r["n_ba"], int(expected["swap_valid"]))
                self.assertEqual(r["n_both"], int(expected["both_orders_n"]))
                self.assertAlmostEqual(r["ab"], float(expected["base_rate"]))
                self.assertAlmostEqual(
                    r["ba"] * r["n_ba"], int(expected["swap_matches"])
                )
                self.assertAlmostEqual(r["s"], 1 - float(expected["swap_rate"]))
        self.assertEqual(models["gpt-6-luna"]["missing_ab"], 1)
        self.assertEqual(models["GigaChat-3-Lightning"]["missing_ba"], 1)
        # Ultra changed 19 of its 46 mistakes and 23 of 154 correct AB decisions.
        self.assertAlmostEqual(
            models["GigaChat-3-Ultra"]["auc"], (19 / 46 + 131 / 154) / 2
        )
        main, unanimous, split = summaries
        self.assertEqual(
            (main["human"], main["length"], main["length_ties"]), (0.845, 0.595, 14)
        )
        self.assertEqual((unanimous["n"], unanimous["human"]), (76, 1))
        self.assertEqual((split["n"], split["human"]), (124, 0.75))
        self.assertAlmostEqual(unanimous["median_ab"], 56 / 76)
        self.assertAlmostEqual(split["median_ab"], 76 / 124)
        self.assertAlmostEqual(split["median_auc"], 0.581300813)


if __name__ == "__main__":
    unittest.main()
