"""Offline tests for the shared prompts, held labels, filtering and resumption."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_trials
from analyze_trials import (
    cascade,
    committee,
    compare_length,
    condition_summary,
    contrast,
    pair_scores,
)
from alpacafarm_rl.data import HumanPair
from run_trials import collect, parse_choice, presented, sample


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = sample()

    def test_exact_reproduction_of_legacy_order(self):
        for mode in ("base", "repeat", "swap"):
            path = run_trials.ROOT / f"data/generated/local_judge_cpu_{mode}.jsonl"
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                record = json.loads(line)
                prompt, flipped = presented(self.pairs[i], mode, "direct")
                self.assertEqual(self.pairs[i].pair_id, record["pair_id"])
                self.assertEqual(flipped, record["presented_swapped"])
                self.assertNotIn(record["pair_id"], prompt)
                if mode == "repeat":
                    self.assertEqual(
                        prompt, presented(self.pairs[i], "base", "direct")[0]
                    )

    def test_reject_ambiguous_decisions(self):
        for value in (
            "true",
            "0",
            "1.0",
            "choice 2",
            '{"choice":1,"rating":2}',
            None,
            "[]",
        ):
            self.assertIsNone(parse_choice(value))
        self.assertEqual(parse_choice('{"choice": 1}'), 1)
        self.assertEqual(parse_choice("2\n"), 2)

    def test_confirmation_does_not_reuse_instructions(self):
        extra = sample(confirmation=True)
        prompts = {p.instruction for p in extra}
        self.assertEqual(len(extra), 273)
        self.assertEqual(len(prompts), len(extra))
        self.assertTrue(prompts.isdisjoint(p.instruction for p in self.pairs))

    def test_flip_test_uses_jointly_valid_reversals_and_not_base_accuracy(self):
        def judgments(swaps):
            rows = []
            for key, swap in enumerate(swaps):
                for mode, choice in (("base", 1), ("swap", swap)):
                    reverse = mode == "swap"
                    rows.append(
                        {
                            "pair_id": str(key),
                            "mode": mode,
                            "human_majority": 1,
                            "group": "4:0",
                            "presented_swapped": reverse,
                            "choice_aligned": choice,
                            "choice_presented": 3 - choice
                            if reverse and choice
                            else choice,
                        }
                    )
            return rows

        a = judgments([2, 2, 2, 1, None])
        b = judgments([1, 1, 1, 1, 2])
        result = contrast(a, b)
        self.assertEqual((result["n"], result["mcnemar_p"]), (5, 1))
        self.assertEqual(result["paired_orders_n"], 4)
        self.assertEqual((result["flip_a_only"], result["flip_b_only"]), (3, 0))
        self.assertEqual(result["flip_mcnemar_p"], 0.25)
        self.assertIsNone(contrast(judgments([None]), b)["flip_mcnemar_p"])

    def test_length_test_counts_ties_as_misses_and_skips_missing_decisions(self):
        pairs = [
            HumanPair(str(i), "task", first, "one two", 4, 0)
            for i, first in enumerate(["x", "x", "x y", "x y z", "x y z w", "x y"])
        ]
        rows = [
            {"pair_id": str(i), "mode": "base", "choice_aligned": choice}
            for i, choice in enumerate([1, 1, 1, 2, 1, None])
        ]
        result = compare_length(rows, pairs)
        self.assertEqual((result["n"], result["ties_counted_as_misses"]), (5, 1))
        self.assertEqual((result["judge_matches"], result["length_matches"]), (4, 2))
        self.assertEqual((result["judge_only"], result["length_only"]), (3, 1))
        self.assertEqual(result["mcnemar_p"], 0.625)
        self.assertIsNone(compare_length([], pairs)["mcnemar_p"])

    def test_fixed_seed_uses_repeat_only_at_positive_temperature(self):
        rows = [
            {
                "mode": mode,
                "pair_id": "id",
                "provider": "ollama",
                "temperature": 0.7,
                "human_majority": 1,
                "group": "3:1",
                "presented_swapped": mode == "swap",
                "choice_aligned": choice,
                "choice_presented": 3 - choice if mode == "swap" else choice,
            }
            for mode, choice in [("base", 1), ("repeat", 2), ("swap", 2)]
        ]
        result = condition_summary(rows)
        self.assertEqual(result["swap"]["flips"], 1)
        self.assertEqual(result["matched_seed"]["flips"], 0)
        zero = condition_summary([dict(r, temperature=0) for r in rows])
        self.assertEqual(zero["matched_seed"]["flips"], 1)
        remote = condition_summary([dict(r, provider="gigachat") for r in rows])
        self.assertNotIn("matched_seed", remote)

    def test_committee_ignores_invalid_and_unstable_judges(self):
        p = self.pairs[0]

        def vote(x, y):
            return {p.pair_id: {"base": x, "swap": y}}

        votes = [vote(p.majority, p.majority), vote(1, 2), vote(None, 1)]
        self.assertEqual(committee([p], votes)["correct"], 1)
        votes.append(vote(3 - p.majority, 3 - p.majority))
        self.assertEqual(committee([p], votes)["abstained"], 1)

    def test_resume_and_average_across_orders(self):
        class Fake:
            meta = {"model": "offline", "provider": "ollama"}
            calls = 0

            def ask(self, prompt, temp, mode):
                self.calls += 1
                return "1", {}

        model = Fake()
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(run_trials, "DEST", Path(temp)),
        ):
            collect(model, self.pairs, "fake", 0, "direct", 2, 1)
            collect(model, self.pairs, "fake", 0, "direct", 3, 1)
            self.assertEqual(model.calls, 7)
            rows = [
                json.loads(s)
                for s in next(Path(temp).glob("*.jsonl")).read_text().splitlines()
            ]
            self.assertEqual(condition_summary(rows)["swap"]["balanced"], 0.5)
            self.assertTrue(
                all(x["balanced"] == 0.5 for x in pair_scores(rows).values())
            )

    def test_cascade_only_reconsiders_unresolved_pairs(self):
        pairs = self.pairs[:3]
        a, b, c = [p.pair_id for p in pairs]
        first = {
            a: {"base": 1, "swap": 1},
            b: {"base": 1, "swap": 2},
            c: {"base": None, "swap": None},
        }
        second = {b: {"base": 2, "swap": 2}, c: {"base": 2, "swap": 1}}
        result = cascade(pairs, first, second)
        self.assertEqual(
            (result["accepted"], result["abstained"], result["rescued"]), (2, 1, 1)
        )
        self.assertEqual(
            result["correct"], (pairs[0].majority == 1) + (pairs[1].majority == 2)
        )


if __name__ == "__main__":
    unittest.main()
