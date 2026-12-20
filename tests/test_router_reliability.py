"""Offline regression checks for the 50-pair and shared-seed RouterAI samples."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_router_reliability as router
from alpacafarm_rl.data import HumanPair


class RouterReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = router.analyze()

    def test_require_the_same_seeds_across_models(self):
        blocks = {(m, "p", s) for m in "ab" for s in router.SEEDS}
        blocks.remove(("a", "p", 11))
        blocks.remove(("b", "p", 42))
        self.assertEqual(router.common_seeds(["p"], "ab", blocks), {"p": [23, 43, 101]})
        blocks.remove(("a", "p", 43))
        self.assertEqual(router.common_seeds(["p"], "ab", blocks), {})

    def test_equal_pair_weight_and_first_order_error(self):
        pairs = {
            "p": HumanPair("p", "q1", "x", "y", 4, 0),
            "q": HumanPair("q", "q2", "x", "y", 3, 1),
        }
        seeds = {"p": router.SEEDS[:3], "q": router.SEEDS}
        blocks = {
            ("m", pid, seed): {
                (0.7, "direct", "base"): 1 if pid == "p" else 2,
                (0.7, "direct", "swap"): 1,
            }
            for pid in pairs
            for seed in seeds[pid]
        }
        inputs = pairs, blocks, "m", 0.7, "direct", seeds
        per_block = router.score(*inputs, equal_pairs=False)
        per_pair = router.score(*inputs, equal_pairs=True)
        self.assertAlmostEqual(per_block["s"], 3 / 8)
        self.assertAlmostEqual(per_pair["s"], 0.5)
        self.assertAlmostEqual(per_pair["human"], 0.875)
        self.assertAlmostEqual(per_pair["a"], 0.75)
        self.assertAlmostEqual(per_pair["auc"], 1)
        self.assertAlmostEqual(router.review(per_pair)["error_coverage"], 1)

    def test_frozen_temperature_series(self):
        rows = self.tables["router50"]
        self.assertEqual(len(rows), 26)
        cold, hot = (
            {r["model"]: r for r in rows if r["temperature"] == t} for t in router.TEMPS
        )
        self.assertEqual(len(cold), 13)
        self.assertEqual(cold.keys(), hot.keys())
        self.assertEqual(sum(r["n_blocks"] for r in cold.values()), 3161)
        self.assertEqual(sum(cold[m]["s"] > hot[m]["s"] for m in cold), 11)
        expected = {
            (0.7, "mean"): (0.751308817, 0.702821289, 0.671924976),
            (1.2, "mean"): (0.743948444, 0.676147001, 0.679629863),
            (0.7, "median"): (0.771255061, 0.73, 0.682840971),
            (1.2, "median"): (0.761904762, 0.709523810, 0.681775195),
        }
        for r in self.tables["router50_summary"]:
            values = expected.pop((r["temperature"], r["statistic"]))
            for name, value in zip(("a", "s", "auc"), values):
                self.assertAlmostEqual(r[name], value)
        self.assertFalse(expected)

    def test_shared_sample_and_pooled_review(self):
        self.assertEqual(len(self.tables["router43"]), 52)
        # Review rate, fraction of first-order errors flagged, and risk by flag.
        expected = {
            ("direct", 0.7): (0.318545, 0.600937, 0.492044, 0.152739),
            ("direct", 1.2): (0.344514, 0.631299, 0.472696, 0.145099),
            ("rubric", 0.7): (0.297973, 0.582565, 0.455373, 0.138495),
            ("rubric", 1.2): (0.333244, 0.638347, 0.473920, 0.134195),
        }
        for row in self.tables["router43_summary"]:
            self.assertEqual((row["n_pairs"], row["blocks_per_model"]), (43, 162))
            self.assertAlmostEqual(row["human"], 144 / 172)
            rates = expected.pop((row["strategy"], row["temperature"]))
            for key, value in zip(
                ("review_share", "error_coverage", "risk_changed", "risk_stable"), rates
            ):
                self.assertAlmostEqual(row[key], value, delta=1e-6)
        self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
