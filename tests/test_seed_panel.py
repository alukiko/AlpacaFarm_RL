"""Offline tests for blind ballots and repeated, seed-matched judgments."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gpt_ballots as gpt
from analyze_panel import swap_vs_repeat
import analyze_seed_panel as panel
import blind_packets as blind
import run_seed_panel as runner
from alpacafarm_rl.data import HumanPair
from run_trials import MODELS, Local


def examples(n):
    # Even and odd first hex digits have opposite starting orientations.
    return [
        HumanPair(f"{i % 2}-{i}", f"Task {i}", f'One "{i}"\nα', f"Two {i}", 3, 1)
        for i in range(n)
    ]


class BlindBallotTests(unittest.TestCase):
    def test_blinded_packets_and_ballots_round_trip_original_text(self):
        pairs = examples(2 * blind.BATCH)
        ballots = {}
        for variant in ("A", "B"):
            hashes = blind.fingerprints(pairs, variant)
            lines = []
            for number, content in blind.packets(pairs, variant):
                self.assertEqual(
                    hashes[number], hashlib.sha256(content.encode()).hexdigest()
                )
                instructions, *tasks = content.splitlines()
                self.assertEqual(instructions, blind.INSTRUCTIONS)
                self.assertEqual(len(tasks), blind.BATCH)
                choices = []
                for j, line in enumerate(tasks):
                    i = len(lines) * blind.BATCH + j
                    pair = pairs[i]
                    task = json.loads(line)
                    a, b = pair.output_1, pair.output_2
                    if bool(i % 2) != (variant == "B"):
                        a, b = b, a
                    self.assertEqual(
                        task, {"id": i + 1, "task": pair.instruction, "1": a, "2": b}
                    )
                    # The judge always prefers original text 1, regardless of slot.
                    choices.append("1" if task["1"] == pair.output_1 else "2")
                lines.append(number + " " + "".join(choices))
            ballots[variant] = "\n".join(lines)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gpt, "BALLOTS", Path(tmp)),
        ):
            for session, variant in enumerate(("A", "B", "A"), 1):
                (Path(tmp) / f"sol_{session}.txt").write_text(
                    ballots[variant], encoding="utf-8-sig"
                )
            rows = gpt.load_ballots("sol", pairs)
        self.assertEqual(len(rows), 3 * len(pairs))
        for row in rows:
            i = row["id"] - 1
            variant = "B" if row["mode"] == "swap" else "A"
            self.assertEqual(row["pair_id"], pairs[i].pair_id)
            self.assertEqual(row["packet"], f"{variant}{i // blind.BATCH + 1:02d}")
            self.assertEqual(row["choice_aligned"], 1)
        result = swap_vs_repeat(rows)
        self.assertEqual((result["n"], result["delta"]), (len(pairs), 0))

    def test_reject_incomplete_duplicate_misordered_or_malformed_ballots(self):
        first = "01 " + "1" * blind.BATCH
        last = "02 " + "2" * blind.BATCH
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ballot.txt"
            for lines in (
                [first],
                [first, last, last],
                [first, first],
                [last, first],
                [first, last[:-1]],
                [first, last[:-1] + "3"],
                [first, last + "1"],
            ):
                path.write_text("\n".join(lines), encoding="utf-8")
                with self.subTest(lines=lines), self.assertRaises(ValueError):
                    gpt.read_choices(path, 2 * blind.BATCH)

    def test_excess_disagreement_uses_only_complete_triplets(self):
        decisions = [(1, 2, 1)] * 4 + [(1, 1, 2), (2, 1, 1), (2, 2, 2), (1, 2, None)]
        rows = [
            {"pair_id": str(i), "mode": mode, "choice_aligned": choice}
            for i, triplet in enumerate(decisions)
            for mode, choice in zip(("base", "swap", "repeat"), triplet, strict=True)
        ]
        result = swap_vs_repeat(rows)
        self.assertEqual(result["n"], 7)
        self.assertEqual((result["swap_only"], result["repeat_only"]), (4, 1))
        self.assertEqual(result["delta"], 3 / 7)
        self.assertEqual(result["p"], 0.375)


class SeedMetricTests(unittest.TestCase):
    def test_control_checks_each_order_within_the_same_pair(self):
        baseline = {"a": {"base": 1, "swap": 2}, "b": {"base": 1, "swap": 1}}
        repeat = {"b": {"base": 1, "swap": 1}, "a": {"base": 2, "swap": 2}}
        control = panel.compare_repeat(baseline, repeat)
        self.assertEqual((control["changed"], control["n"]), (1, 4))
        self.assertEqual(control["changed_pairs"], {"base": ["a"], "swap": []})
        with self.assertRaises(ValueError):
            panel.compare_repeat(baseline, {"a": repeat["a"]})

    def test_seed_pairs_within_order_and_majority_vote_across_seeds(self):
        item = panel.item_metrics([1, 1, 1, 2, 2], [1, 2, 2, 2, 2], truth=1)
        # 3*2 + 1*4 discordant seed pairs among 2 * C(5, 2) comparisons.
        self.assertEqual((item["seed_misses"], item["seed_rate"]), (10, 0.5))
        self.assertEqual((item["order_misses"], item["order_rate"]), (2, 0.4))
        self.assertEqual((item["base_accuracy"], item["balanced_accuracy"]), (0.6, 0.4))
        self.assertEqual((item["vote_base"], item["vote_swap"]), (1, 2))
        stable = panel.item_metrics([2] * 5, [2] * 5, truth=2)
        summary = panel.summarize_seeds([item, stable])
        self.assertEqual((summary["pairs"], summary["calls"]), (2, 20))
        self.assertEqual((summary["order_checks"], summary["seed_checks"]), (10, 40))
        self.assertEqual((summary["order_rate"], summary["seed_rate"]), (0.2, 0.25))
        self.assertEqual(summary["vote_flips"], 1)
        self.assertEqual(summary["vote_stable_correct"], 1)
        self.assertEqual(summary["vote_balanced"], 0.75)
        self.assertAlmostEqual(summary["vote_minus_single"]["delta"], 0.05)
        self.assertAlmostEqual(summary["order_minus_seed"]["delta"], -0.05)

    def test_always_flipping_does_not_require_a_fixed_slot_across_seeds(self):
        item = panel.item_metrics([1, 1, 2], [2, 2, 1], truth=1)
        self.assertEqual((item["always_flip"], item["always_same_slot"]), (1, 0))
        self.assertEqual(item["seed_rate"], 4 / 6)

    def test_vote_requires_complete_odd_seed_sets(self):
        for a, b in [
            ([], []),
            ([1], [1]),
            ([1] * 4, [2] * 4),
            ([1] * 3, [2] * 5),
            ([1] * 3, [2, None, 2]),
        ]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                panel.item_metrics(a, b, truth=1)


class SeedRunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        httpx = Mock()
        stack.enter_context(patch.dict(sys.modules, {"httpx": httpx}))
        self.client = httpx.Client.return_value
        self.client.get.return_value.raise_for_status.return_value.json.return_value = {
            "models": [{"name": MODELS["q4"], "digest": "offline"}],
            "version": "test",
        }
        self.client.post.return_value.raise_for_status.return_value.json.return_value = {
            "response": '{"choice":1}'
        }

    def test_seed_in_request_and_log_agree_including_zero_and_legacy_defaults(self):
        for fixed, temp, expected in (
            (0, 0.7, [0, 0, 0]),
            (11, 1.2, [11, 11, 11]),
            (None, 0.7, [42, 43, 43]),
            (None, 0, [42, 42, 42]),
        ):
            model = Local("q4", fixed_seed=fixed)
            for mode, seed in zip(("base", "swap", "repeat"), expected, strict=True):
                _, details = model.ask("test", temp, mode)
                options = self.client.post.call_args.kwargs["json"]["options"]
                self.assertEqual((options["seed"], details["seed"]), (seed, seed))
                self.assertEqual(options["temperature"], temp)

    def run_panel(self, *args):
        pairs = examples(3)
        with (
            patch.object(sys, "argv", ["run_seed_panel.py", "--models", "q4", *args]),
            patch.object(runner, "sample", return_value=pairs),
            patch.object(runner, "DEST", self.folder),
            patch.object(runner, "SIZE", 2),
            redirect_stdout(StringIO()),
        ):
            runner.main()
        return pairs[:2]

    def test_control_saves_only_seed_42_in_a_separate_directory(self):
        pairs = self.run_panel("--repeat-control")
        self.assertEqual(self.client.post.call_count, 16)
        self.assertEqual([p.name for p in self.folder.iterdir()], ["repeat_42"])
        for method, temp in product(runner.STRATEGIES, runner.TEMPS):
            path = self.folder / "repeat_42" / f"q4_{method}_{temp}.jsonl"
            panel.read_run(path, pairs, "q4", method, temp, 42)

    def test_two_orders_per_seed_for_every_method_and_temperature(self):
        pairs = self.run_panel()
        self.assertEqual(self.client.post.call_count, 80)
        self.assertEqual(self.client.close.call_count, 5)
        with patch.object(panel, "DEST", self.folder):
            for method, temp in product(("direct", "rubric"), (0.7, 1.2)):
                summary, items, runs = panel.condition("q4", method, temp, pairs, [])
                self.assertEqual(set(runs), {11, 23, 42, 43, 101})
                self.assertEqual(summary["order_flips"], 10)
                self.assertEqual(summary["same_slot_all_calls"], 2)
                self.assertEqual(summary["seed_changes"], 0)
                self.assertEqual(items[0]["base_text_ids"], "1 1 1 1 1")
                self.assertEqual(items[1]["base_text_ids"], "2 2 2 2 2")
                self.assertEqual(items[1]["swap_text_ids"], "1 1 1 1 1")

    def test_vote_rejects_an_entire_seed_from_another_model_version(self):
        pairs = self.run_panel()
        path = self.folder / "23" / "q4_direct_0.7.jsonl"
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        for row in rows:
            row["digest"] = "different-weights"
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        with (
            patch.object(panel, "DEST", self.folder),
            self.assertRaisesRegex(ValueError, "Mixed model versions"),
        ):
            panel.condition("q4", "direct", 0.7, pairs, [])

    def test_seed_reader_rejects_missing_duplicate_invalid_or_changed_records(self):
        pairs = self.run_panel()
        path = self.folder / "11" / "q4_direct_0.7.jsonl"
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        corrupt = [rows[:-1], rows + rows[:1], [rows[1], *rows[1:]]]
        for fields in (
            {"seed": 23},
            {"fixed_seed": 23},
            {"version": "other"},
            {"prompt_sha256": "wrong"},
            {"human_majority": 2},
            {"presented_swapped": True},
            {"choice_aligned": 2},
            {"choice_aligned": None, "choice_presented": None},
        ):
            corrupt.append([dict(rows[0], **fields), *rows[1:]])
        for i, invalid in enumerate(corrupt):
            path.write_text("\n".join(map(json.dumps, invalid)), encoding="utf-8")
            with self.subTest(case=i), self.assertRaises(ValueError):
                panel.read_run(path, pairs, "q4", "direct", 0.7, 11)


if __name__ == "__main__":
    unittest.main()
