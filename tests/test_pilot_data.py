"""Regression checks for human grouping, cross-source matching and denominator choices."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_pilot_data as pilot  # noqa: E402


def row(a="A", b="B", vote=1, worker=0, question="ask"):
    return {
        "instruction": question,
        "output_1": a,
        "output_2": b,
        "preference": vote,
        "annotator_index": worker,
    }


class PilotDataTests(unittest.TestCase):
    def setUp(self):
        self.pair = pilot.HumanPair("p", "ask", "A", "B", 3, 1)

    def match(self, *rows):
        return pilot.match_judge([self.pair], rows)["p"]

    def test_group_unordered_votes_and_reject_duplicate_worker(self):
        rows = [row(), row("B", "A", 2, 1), row(worker=2), row(vote=2, worker=3)]
        pairs, info = pilot.audit_humans(rows)
        self.assertEqual(info["pairs"], 1)
        self.assertEqual((pairs[0].votes_1, pairs[0].votes_2), (3, 1))
        with self.assertRaisesRegex(ValueError, "annotator_index"):
            pilot.audit_humans(rows + [row("B", "A", 1, 0)])

    def test_invalid_human_inputs_cannot_change_counts_silently(self):
        for bad in (row(b=" "), row(vote=True), row(vote=None), row(vote=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pilot.audit_humans([bad])

    def test_reversed_judge_votes_keep_explicit_tie(self):
        for source, expected in ((1, 2), (2, 1), (0, 0)):
            self.assertEqual(
                self.match(row("B", "A", source)), ("exact_swapped", expected)
            )
            self.assertEqual(
                self.match(row(" B ", "A\n", source)),
                ("whitespace_only_swapped", expected),
            )

    def test_no_guessing_from_instruction_or_partial_match(self):
        for candidate in (row(question="else"), row(b="C"), row(b="\n"), row(a="a")):
            self.assertEqual(self.match(candidate), ("unmatched", None))
        self.assertEqual(self.match(row(vote=None)), ("exact_missing_vote", None))
        self.assertEqual(self.match(row(), row(vote=None)), ("exact_ambiguous", None))

    def test_exact_precedence_and_ambiguous_whitespace(self):
        self.assertEqual(self.match(row(), row(" A", "B", 2)), ("exact_direct", 1))
        self.assertEqual(
            self.match(row(" A"), row(" A")), ("whitespace_only_ambiguous", None)
        )
        similar = pilot.HumanPair("q", "ask", "A ", "B", 4, 0)
        matches = pilot.match_judge([self.pair, similar], [row("A", " B")])
        self.assertEqual(set(matches.values()), {("whitespace_only_ambiguous", None)})

    def test_whitespace_cannot_resolve_an_indistinguishable_orientation(self):
        self.pair = pilot.HumanPair("p", "ask", "A", " A", 3, 1)
        self.assertEqual(self.match(row(" A", "A")), ("exact_swapped", 2))
        self.assertEqual(
            self.match(row(" A ", "A")), ("whitespace_only_ambiguous", None)
        )

    def test_equal_word_counts_are_baseline_errors(self):
        result = pilot.length_baseline([self.pair])
        self.assertEqual(result["error"]["count"], 1)
        self.assertIsNone(result["longer_majority_unequal"]["rate"])

    def test_snapshot_matches_expected_denominators(self):
        data = pilot.audit(draws=50)
        self.assertEqual(data["human"]["vote_counts"], {4: 645, 5: 2, 6: 1})
        majority = data["overlap"]["majority"]
        self.assertEqual((majority["n"], majority["reliable"]), (498, 3))
        self.assertEqual(majority["exact_ambiguous"], 1)
        self.assertEqual(majority["whitespace_only_direct"], 1)
        self.assertEqual(data["published_gpt4"]["missing_or_invalid"]["output_2"], 2)
        stats = data["length_analysis"]
        self.assertEqual(
            (stats["longer_votes"], stats["votes_on_unequal_pairs"]), (1356, 2364)
        )
        self.assertAlmostEqual(
            stats["effects"]["gap_any_disagreement"]["estimate"], 203 / 316 - 241 / 329
        )


if __name__ == "__main__":
    unittest.main()
