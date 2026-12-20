"""Verify the frozen RouterAI panel without a key, network access or NumPy."""

import csv
import gzip
import json
import math
import re
import sys
import unittest
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import run_trials as rt  # noqa: E402

TEMPS, TAGS = (0.7, 1.2), ("direct", "rubric")
SEEDS, ORDERS = (11, 23, 42, 43, 101), ("base", "swap")
ROUTES = json.loads((HERE / "routes.json").read_text(encoding="utf-8"))
PAIRS = {p.pair_id: p for p in rt.sample()[:50]}
KEY = "model pair_id seed strategy temperature mode".split()
COMMON = set(
    KEY
    + "agreement human_majority presented_swapped prompt_sha256 route seconds status utc".split()
)
SUCCESS = COMMON | set(
    "choice_aligned choice_presented cost fenced finish input_tokens output_tokens provider response_sha256 version".split()
)


def journal(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def table(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in KEY)


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = journal("journal.jsonl.gz")
        cls.data = {key(r): r for r in cls.rows}
        cls.errors = journal("errors.jsonl.gz")
        cls.extra = journal("preflight.jsonl")

    def test_published_fields_and_retries(self):
        # Reject new fields such as raw messages or headers in any public log.
        for r in self.rows + self.extra + self.errors:
            allowed = COMMON | {"backoff", "error"} if "error" in r else SUCCESS
            self.assertEqual(set(r), allowed)
            self.assertFalse(re.search(r"sk-[\w-]{20,}|Bearer\s+\S+|@", str(r)))
        self.assertEqual(len(self.errors), 297)
        self.assertTrue(all(r["error"] and key(r) in self.data for r in self.errors))
        self.assertEqual([r["model"] for r in self.extra], ["sber/gigachat-3-pro"] * 4)
        self.assertEqual(
            round(math.fsum(r["cost"] for r in self.rows + self.extra), 2), 192.19
        )

    def test_design_and_coverage(self):
        self.assertEqual(len(self.rows), 26000)
        self.assertEqual(len(self.data), 26000)
        self.assertEqual(len(ROUTES), 13)
        self.assertEqual(len({p.instruction for p in PAIRS.values()}), 49)
        self.assertEqual(
            Counter(p.agreement for p in PAIRS.values()), {"4:0": 18, "3:1": 32}
        )
        groups = defaultdict(list)
        for k in product(ROUTES, PAIRS, SEEDS, TAGS, TEMPS, ORDERS):
            m, pid, _, tag, t, mode = k
            r, p = self.data[k], PAIRS[pid]
            prompt, swap = rt.presented(p, mode, tag)
            self.assertEqual((r["status"], r["route"]), (200, ROUTES[m]))
            self.assertEqual(r["prompt_sha256"], sha256(prompt.encode()).hexdigest())
            self.assertEqual(
                (r["human_majority"], r["agreement"]), (p.majority, p.agreement)
            )
            self.assertEqual(r["presented_swapped"], swap)
            slot = r["choice_presented"]
            self.assertIn(slot, (1, 2, None))
            self.assertEqual(r["choice_aligned"], 3 - slot if slot and swap else slot)
            groups[m, t].append(r)
        missing = Counter()
        for row in table("coverage.csv"):
            t = float(row["temperature"])
            group = groups.pop((row["model"], t))
            bad = sum(r["choice_aligned"] is None for r in group)
            missing[t] += bad
            self.assertEqual(
                (int(row["responses"]), int(row["valid"]), int(row["invalid"])),
                (1000, 1000 - bad, bad),
            )
            self.assertAlmostEqual(
                float(row["cost_rub"]), math.fsum(r["cost"] for r in group)
            )
        self.assertFalse(groups)
        self.assertEqual(missing, {0.7: 54, 1.2: 139})

    def test_matched_counts_and_slides(self):
        # Recount binary outcomes from individual choices, independently of report.py.
        observations = defaultdict(list)
        blocks = 0
        for m, pid in product(ROUTES, PAIRS):
            complete = [
                s
                for s in SEEDS
                if all(
                    self.data[m, pid, s, a, t, o]["choice_aligned"] is not None
                    for a, t, o in product(TAGS, TEMPS, ORDERS)
                )
            ]
            blocks += len(complete)
            for tag, t in product(TAGS, TEMPS):
                choices = [
                    [self.data[m, pid, s, tag, t, o]["choice_aligned"] for o in ORDERS]
                    for s in complete
                ]
                for a in (tag, "both"):
                    observations[m, a, t, "agreement"].extend(
                        c == PAIRS[pid].majority for pair in choices for c in pair
                    )
                    observations[m, a, t, "order_change"].extend(
                        x != y for x, y in choices
                    )
                    observations[m, a, t, "seed_change"].extend(
                        x != y
                        for order in zip(*choices)
                        for x, y in combinations(order, 2)
                    )
        self.assertEqual(blocks, 3161)
        metrics = table("metrics.csv")
        self.assertEqual(len(metrics), 294)
        self.assertEqual(
            len({(r["model"], r["strategy"], r["metric"]) for r in metrics}), 294
        )
        for row in metrics:
            m, a, metric = row["model"], row["strategy"], row["metric"]
            if metric not in ("agreement", "order_change", "seed_change"):
                continue
            rates = []
            for t, suffix in zip(TEMPS, ("07", "12")):
                if m == "macro":
                    rate = 100 * mean(
                        mean(observations[x, a, t, metric]) for x in ROUTES
                    )
                else:
                    obs = observations[m, a, t, metric]
                    self.assertEqual(len(obs), int(row["n_per_temp"]))
                    self.assertEqual(sum(obs), int(row["count_" + suffix]))
                    rate = 100 * mean(obs)
                self.assertAlmostEqual(rate, float(row["pct_" + suffix]), delta=1e-6)
                rates.append(rate)
            self.assertAlmostEqual(
                rates[1] - rates[0], float(row["delta_pp"]), delta=1e-6
            )
        shifts = Counter()
        less_stable = 0
        for m in ROUTES:
            direct, rubric = [
                sum(sum(observations[m, a, t, "order_change"]) for t in TEMPS)
                for a in TAGS
            ]
            shifts[(rubric > direct) - (rubric < direct)] += 1
            cold, hot = [sum(observations[m, "both", t, "order_change"]) for t in TEMPS]
            less_stable += hot > cold
        self.assertEqual(shifts, {-1: 6, 1: 6, 0: 1})
        self.assertEqual(less_stable, 11)


if __name__ == "__main__":
    unittest.main()
