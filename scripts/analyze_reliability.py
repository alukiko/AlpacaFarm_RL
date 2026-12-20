"""Reproduce the 13-judge reliability tables after analyze_panel.py, offline.

AB and BA use valid decisions in each order. Stability and error detection
require both. All rates are fractions. Repeats do not enter these tables.
"""

from __future__ import annotations

import csv
import math
from statistics import mean, median

from run_trials import ROOT, sample
from alpacafarm_rl.analysis import length_choice

PANEL = ROOT / "results/ultra_panel"
OUT = ROOT / "results/reliability"


def error_auc(
    wrong: list[bool], changed: list[bool], weights: list[float] | None = None
) -> float | None:
    """Binary ROC AUC: half the sum of sensitivity and specificity.

    An error is a disagreement with the majority in AB. The alarm is a
    change of chosen text under BA. Equal scores get half credit.
    """
    if weights is None:
        weights = [1.0] * len(wrong)
    cells = [[[], []], [[], []]]
    for error, alarm, w in zip(wrong, changed, weights, strict=True):
        if error not in (0, 1) or alarm not in (0, 1):
            raise ValueError("Expected binary errors and alarms")
        if not math.isfinite(w) or w < 0:
            raise ValueError("Weights must be finite and nonnegative")
        cells[int(error)][int(alarm)].append(w)
    (tn, fp), (fn, tp) = [list(map(math.fsum, row)) for row in cells]
    if not (tp + fn and tn + fp):
        return None
    return (tp / (tp + fn) + tn / (tn + fp)) / 2


def read_orders(pairs):
    """Verify the two planned rows per pair, including explicit abstentions."""
    with (PANEL / "judges.csv").open(encoding="utf-8-sig", newline="") as stream:
        models = [r["model"] for r in csv.DictReader(stream)]
    if len(models) != 13 or len(set(models)) != 13:
        raise ValueError("Expected 13 distinct models")
    orders = {name: {} for name in models}
    with (PANEL / "decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            mode = r["mode"]
            if mode == "repeat":
                continue
            pair = pairs[int(r["id"]) - 1]
            key = pair.pair_id, mode
            choices = orders[r["model"]]
            if mode not in ("base", "swap") or key in choices:
                raise ValueError(f"Unexpected or duplicate decision: {key}")
            swapped = bool(int(pair.pair_id[0], 16) % 2) != (mode == "swap")
            slot = r["choice_presented"]
            text = str(3 - int(slot)) if swapped and slot else slot
            if (
                pair.pair_id != r["pair_id"]
                or pair.agreement != r["group"]
                or pair.majority != int(r["human_majority"])
                or str(swapped) != r["presented_swapped"]
                or slot not in ("", "1", "2")
                or text != r["choice_aligned"]
            ):
                raise ValueError(f"Invalid panel labels or alignment: {key}")
            choices[key] = int(text) if text else None
    if any(len(v) != 2 * len(pairs) for v in orders.values()):
        raise ValueError("Missing panel row: record an explicit abstention instead")
    return orders


def score(pairs, choices):
    correct_ab, correct_ba, wrong, changed = [], [], [], []
    for pair in pairs:
        a = choices[pair.pair_id, "base"]
        b = choices[pair.pair_id, "swap"]
        if a is not None:
            correct_ab.append(a == pair.majority)
        if b is not None:
            correct_ba.append(b == pair.majority)
        if a is not None and b is not None:
            wrong.append(a != pair.majority)
            changed.append(a != b)
    return {
        "n_ab": len(correct_ab),
        "n_ba": len(correct_ba),
        "n_both": len(wrong),
        "missing_ab": len(pairs) - len(correct_ab),
        "missing_ba": len(pairs) - len(correct_ba),
        "ab": mean(correct_ab) if correct_ab else None,
        "ba": mean(correct_ba) if correct_ba else None,
        "s": mean(not flip for flip in changed) if changed else None,
        "auc": error_auc(wrong, changed),
    }


def build():
    pairs = sample()
    orders = read_orders(pairs)
    results, summaries = [], []
    for group in ("all", "4:0", "3:1"):
        subset = [p for p in pairs if group == "all" or p.agreement == group]
        # Both references use the full subset. Each held-out voter agrees
        # with the other three iff they chose the majority on these pairs.
        longer = [length_choice(p.output_1, p.output_2) for p in subset]
        references = {
            "group": group,
            "n": len(subset),
            "human": mean(max(p.votes_1, p.votes_2) / 4 for p in subset),
            "length": mean(c == p.majority for c, p in zip(longer, subset)),
            "length_ties": longer.count(0),
        }
        rows = [
            {"model": name, **references, **score(subset, choices)}
            for name, choices in orders.items()
        ]
        results.extend(rows)
        summaries.append(
            {
                **references,
                "judges": len(rows),
                **{
                    f"median_{k}": median(r[k] for r in rows)
                    for k in ("ab", "ba", "s", "auc")
                },
            }
        )
    return results, summaries


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for filename, rows in zip(("main.csv", "main_summary.csv"), build()):
        with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
