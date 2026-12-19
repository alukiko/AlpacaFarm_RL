"""Prevent leakage and accidental last-position tie breaking in panel replay."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_committee import KEYS, panel, position_controls, sample, tally, two_prompts
from alpacafarm_rl.panel import cascade, choice, cross_fit, fit, fold_id, logit, vote


class CommitteeTests(unittest.TestCase):
    def test_source_and_displayed_first_are_different(self):
        controls = position_controls(sample())
        self.assertEqual(controls["swapped"], 97)
        self.assertEqual(controls["source_first"]["errors"], 95)
        self.assertEqual(controls["presented_first"]["errors"], 104)

    def test_vote_requires_two_complete_orders(self):
        for a, b in ((1, 2), (2, 1), (None, 1), (1, None), (None, None)):
            self.assertEqual(vote(a, b), 0)
        self.assertEqual(vote(1, 1), 1)
        self.assertEqual(vote(2, 2), -1)

    def test_cost_threshold_and_tie(self):
        self.assertEqual(cascade((-1, 1, 1, 1), 1), (2, 2))
        self.assertEqual(cascade((0, 1, 1, 1), 3), (1, 8))
        self.assertEqual(cascade((0, -1, 0, 1), 1), (None, 8))
        self.assertEqual(cascade((0, -1, -1, 0), 3), (None, 8))
        self.assertIsNone(tally([None], [1], 2)["error"])

    def test_no_self_training(self):
        self.assertEqual(fold_id("a b"), fold_id("a  b\n"))
        rows = [(1, 1), (-1, 0), (1, -1), (-1, 0)]
        a, _ = cross_fit(rows, [1, 2, 1, 2], [0, 0, 1, 1])
        b, _ = cross_fit(rows, [2, 1, 1, 2], [0, 0, 1, 1])
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2:], b[2:])

    def test_reversing_all_text_ids_reverses_the_score(self):
        w = fit([(1, 1), (1, -1), (-1, 0)], [1, 1, 2])
        self.assertGreater(w[0], 0)
        self.assertAlmostEqual(logit(w, (1, -1)), -logit(w, (-1, 1)))
        self.assertIsNone(choice(logit(w, (0, 0))))

    def test_replay_matches_individual_logs(self):
        pairs = sample()
        results, traces = panel(pairs)
        self.assertEqual(len(set(KEYS)), 13)
        self.assertNotIn("vote", KEYS)
        self.assertEqual(len({t["pair_id"] for t in traces}), 200)
        self.assertEqual(len({t["fold"] for t in traces}), 5)
        methods = results["methods"]
        self.assertEqual(set(results["leaders"].values()), {"ultra"})
        self.assertEqual(methods["selected_oof"], methods["ultra"])
        self.assertEqual(methods["stacked_one_order_oof"]["correct"], 151)
        self.assertEqual(methods["ultra"]["correct"], 154)
        self.assertEqual(methods["cascade_3"]["presentations"], 400 + 42 * 24)
        self.assertEqual(sum(r["cascade_3"] is None for r in traces), 16)
        self.assertEqual(methods["stacked_oof"]["correct"], 147)
        self.assertEqual(results["unanimous_both_orders"]["disagree_with_people"], [63])

    def test_transfer_is_limited_to_qwen(self):
        main = {p.instruction for p in sample()}
        other = sample(confirmation=True)
        self.assertEqual(len({p.instruction for p in other} - main), 273)
        stats = two_prompts(other, True)
        self.assertEqual(stats["direct_stable"]["review"], 96)
        self.assertEqual(stats["direct_then_rubric"]["review"], 84)
        self.assertEqual(stats["direct_then_rubric"]["correct"], 130)
