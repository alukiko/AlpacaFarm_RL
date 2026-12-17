"""Pair-level agreement and order sensitivity for one or two judge conditions.

Each condition contains at most one row per (pair_id, mode). The aligned
choice identifies a text in the source dataset, the presented choice a slot
in the prompt. Rates are fractions. Undefined estimates are returned as None.
"""

from __future__ import annotations

import math
import random
from typing import Any

from .analysis import wilson_interval

Row = dict[str, Any]
GROUPS = ("4:0", "3:1")
SEED = 20261120
RESAMPLES = 5000


def _binary(value: Any) -> bool:
    return type(value) is int and value in (1, 2)


def _rate(count: int, n: int) -> float | None:
    return count / n if n else None


def _index(rows: list[Row]) -> dict[str, dict[str, Row]]:
    """Reject contradictory records, keeping unparseable decisions for coverage."""
    modes = {"base": {}, "swap": {}, "repeat": {}}
    references = {}
    for row in rows:
        key, mode = row["pair_id"], row["mode"]
        if not isinstance(key, str) or not key or mode not in modes:
            raise ValueError(f"Invalid pair or mode: {key!r}, {mode!r}")
        if key in modes[mode]:
            raise ValueError(f"Duplicate {mode} for {key}")
        if row["group"] not in GROUPS or not _binary(row["human_majority"]):
            raise ValueError(f"Invalid human votes for {key}")
        swapped = row["presented_swapped"]
        if not isinstance(swapped, bool):
            raise ValueError(f"Invalid presentation order for {key}")
        # Infer the original order even if the swap arrives before the base.
        original_order = not swapped if mode == "swap" else swapped
        reference = (row["human_majority"], row["group"], original_order)
        if references.setdefault(key, reference) != reference:
            raise ValueError(
                f"Inconsistent human votes or presentation order for {key}"
            )

        slot, choice = row["choice_presented"], row["choice_aligned"]
        if _binary(slot) != _binary(choice):
            raise ValueError(f"Incomplete choice alignment for {key}")
        if _binary(slot) and choice != (3 - slot if swapped else slot):
            raise ValueError(f"Incorrect choice alignment for {key}")
        modes[mode][key] = row
    return modes


def _agreement(rows: list[Row]) -> Row:
    valid = [row for row in rows if _binary(row["choice_aligned"])]
    n = len(valid)
    matches = sum(row["choice_aligned"] == row["human_majority"] for row in valid)
    return {
        "total": len(rows),
        "n": n,
        "invalid": len(rows) - n,
        "matches": matches,
        "agreement": _rate(matches, n),
        "wilson_95": wilson_interval(matches, n),
        "coverage": _rate(n, len(rows)),
    }


def _probe(base: dict[str, Row], other: dict[str, Row], mode: str) -> Row:
    common = base.keys() & other.keys()
    valid = [
        (base[key], other[key])
        for key in common
        if _binary(base[key]["choice_aligned"])
        and _binary(other[key]["choice_aligned"])
    ]
    n = len(valid)
    flipped = [a for a, b in valid if a["choice_aligned"] != b["choice_aligned"]]
    flips = len(flipped)
    stable = n - flips
    stable_matches = sum(
        a["choice_aligned"] == b["choice_aligned"] == a["human_majority"]
        for a, b in valid
    )
    matches = sum(b["choice_aligned"] == b["human_majority"] for _, b in valid)
    result = {
        "total": len(common),
        "base_only": len(base) - len(common),
        "probe_only": len(other) - len(common),
        "invalid": len(common) - n,
        "n": n,
        "flips": flips,
        "flip_rate": _rate(flips, n),
        "flip_wilson_95": wilson_interval(flips, n),
        "stable": stable,
        "consistency": _rate(stable, n),
        "base_matches": sum(
            a["choice_aligned"] == a["human_majority"] for a, _ in valid
        ),
        "matches": matches,
        "agreement": _rate(matches, n),
        "stable_matches": stable_matches,
        "stable_agreement": _rate(stable_matches, stable),
        "stable_wilson_95": wilson_interval(stable_matches, stable),
        "coverage": _rate(stable, len(common)),
    }
    if mode == "swap":
        # A flip under reversal means that both calls selected the same slot.
        result["first_on_flip"] = sum(row["choice_presented"] == 1 for row in flipped)
        result["second_on_flip"] = flips - result["first_on_flip"]
    return result


def summarize(rows: list[Row]) -> Row:
    """Summarize one condition. Base agreement uses all valid base decisions.

    For each probe, total counts IDs recorded in both orders/runs, n counts
    jointly valid decisions, and coverage is stable / total. A missing row
    is reported separately from an attempted call with an invalid choice.
    """
    modes = _index(rows)
    base = list(modes["base"].values())
    return {
        "base": _agreement(base),
        "groups": {
            group: _agreement([row for row in base if row["group"] == group])
            for group in GROUPS
        },
        "swap": _probe(modes["base"], modes["swap"], "swap"),
        "repeat": _probe(modes["base"], modes["repeat"], "repeat"),
    }


def bootstrap_interval(differences: list[float]) -> list[float] | None:
    """Resample whole pairs and return the nearest-rank 2.5% and 97.5% quantiles."""
    n = len(differences)
    if not n:
        return None
    rng = random.Random(SEED)
    estimates = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(RESAMPLES))
    return [estimates[math.ceil(RESAMPLES * q) - 1] for q in (0.025, 0.975)]


def _mcnemar(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial test conditional on the discordant pairs."""
    discordant = a_only + b_only
    tail = sum(math.comb(discordant, i) for i in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / (2**discordant))


def discordance(differences: list[int]) -> tuple[int, int, float | None]:
    """Return A-only, B-only and exact McNemar p for paired binary events A − B."""
    if any(d not in (-1, 0, 1) for d in differences):
        raise ValueError("McNemar's test requires binary events")
    a_only, b_only = differences.count(1), differences.count(-1)
    return a_only, b_only, _mcnemar(a_only, b_only) if differences else None


def paired(a: list[Row], b: list[Row]) -> Row:
    """A minus B in agreement with humans on common, valid base pair IDs."""
    left = _index(a)["base"]
    right = _index(b)["base"]
    common = left.keys() & right.keys()
    differences = []
    a_matches = b_matches = 0
    for key in sorted(common):
        x, y = left[key], right[key]
        if x["human_majority"] != y["human_majority"] or x["group"] != y["group"]:
            raise ValueError(f"Inconsistent human votes across conditions for {key}")
        if not _binary(x["choice_aligned"]) or not _binary(y["choice_aligned"]):
            continue
        x_match = x["choice_aligned"] == x["human_majority"]
        y_match = y["choice_aligned"] == y["human_majority"]
        a_matches += x_match
        b_matches += y_match
        differences.append(x_match - y_match)

    n = len(differences)
    a_only, b_only, p = discordance(differences)
    return {
        "total": len(common),
        "invalid": len(common) - n,
        "n": n,
        "a_matches": a_matches,
        "b_matches": b_matches,
        "a_only": a_only,
        "b_only": b_only,
        "delta": _rate(a_matches - b_matches, n),
        "bootstrap_95": bootstrap_interval(differences),
        "mcnemar_p": p,
        "seed": SEED,
        "resamples": RESAMPLES,
    }
