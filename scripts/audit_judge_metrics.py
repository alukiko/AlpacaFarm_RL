"""Audit the original CPU pilot and the 13 first-presentation judges offline."""

import csv
import json
from math import comb

from analyze_trials import LABELS, load_run
from analyze_ultra import NAMES, holm, read_runs
from run_local_judge import MODEL, MODEL_ID, OPTIONS
from run_trials import DEST, ROOT, parse_choice, sample
from alpacafarm_rl.analysis import length_choice, wilson_interval
from alpacafarm_rl.trial_stats import discordance

RESULTS = ROOT / "results"
OUT = RESULTS / "pilot_judges"
PILOT = "Qwen3 4B (CPU pilot)"
PANEL = 13


def first_choices(rows, pairs):
    """Check the presented position against the source text before scoring."""
    labels = {p.pair_id: p.majority for p in pairs}
    choices = {}
    for row in rows:
        if row["mode"] != "base":
            continue
        key = row["pair_id"]
        if key in choices or key not in labels or labels[key] != row["human_majority"]:
            raise ValueError(f"Bad or duplicate first presentation: {key}")
        swapped = bool(int(key[0], 16) % 2)
        slot = row["choice_presented"]
        if slot is not None and (type(slot) is not int or slot not in (0, 1, 2)):
            raise ValueError(f"Invalid position: {key}")
        # An explicit tie (0) counts as an error. None is unscorable.
        aligned = 3 - slot if swapped and slot else slot
        logged = row["choice_aligned"]
        if (
            row["presented_swapped"] is not swapped
            or type(logged) is not type(aligned)
            or logged != aligned
        ):
            raise ValueError(f"Bad alignment: {key}")
        choices[key] = aligned
    if choices.keys() != labels.keys():
        raise ValueError("Missing records must be logged explicitly")
    return choices


def load_choices(pairs):
    path = ROOT / "data/generated/local_judge_cpu_base.jsonl"
    original = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    for row in original:
        if (row["model"], row["model_id"], row["options"]) != (
            MODEL,
            MODEL_ID,
            OPTIONS,
        ):
            raise ValueError("Unexpected CPU model or configuration")
        if parse_choice(row["response_raw"]) != row["choice_presented"]:
            raise ValueError("CPU choice differs from the original output")
    runs, _ = read_runs(pairs)
    del runs["vote"]  # A derived vote is not a fourteenth model.
    panel = {NAMES[key]: first_choices(rows, pairs) for key, rows in runs.items()}
    for key in ("q4", "vl2", "vl4", "llava"):
        rows = load_run(DEST / f"{key}_direct_0.jsonl", pairs)
        panel[LABELS[key]] = first_choices(rows, pairs)
    if len(panel) != PANEL:
        raise ValueError("Unexpected family of judges")
    return {PILOT: first_choices(original, pairs), **panel}


def threshold_p(errors, n):
    """Exact one-sided binomial test against an error probability >= 0.30."""
    return sum(comb(n, k) * 3**k * 7 ** (n - k) for k in range(errors + 1)) / 10**n


def score(pairs, choices):
    valid = [p for p in pairs if choices[p.pair_id] is not None]
    n = len(valid)
    if not n:
        raise ValueError("No valid decisions for this comparison")
    missed = [choices[p.pair_id] != p.majority for p in valid]
    longer = [length_choice(p.output_1, p.output_2) for p in valid]
    baseline = [choice != p.majority for p, choice in zip(valid, longer, strict=True)]
    errors, length_errors = sum(missed), sum(baseline)
    delta = [b - m for b, m in zip(baseline, missed, strict=True)]
    wins, losses, p_value = discordance(delta)
    low, high = wilson_interval(errors, n)
    return {
        "selected": len(pairs),
        "valid": n,
        "missing": len(pairs) - n,
        "coverage": n / len(pairs),
        "errors": errors,
        "error_rate": errors / n,
        "wilson_low": low,
        "wilson_high": high,
        "length_ties": longer.count(0),
        "length_errors": length_errors,
        "length_error_rate": length_errors / n,
        "error_reduction": (length_errors - errors) / n,
        "judge_only_correct": wins,
        "length_only_correct": losses,
        "mcnemar_p": p_value,
        "threshold_p": threshold_p(errors, n),
    }


def table(panel, pairs, subset):
    rows = [
        {"subset": subset, "model": name, **score(pairs, choices)}
        for name, choices in panel.items()
    ]
    # The original pilot was a separate run. Adjust each panel endpoint separately.
    family = [row for row in rows if row["model"] != PILOT]
    for field in ("mcnemar_p", "threshold_p"):
        adjusted = holm([row[field] for row in family])
        for row in rows:
            row[field + "_holm"] = None
        for row, value in zip(family, adjusted, strict=True):
            row[field + "_holm"] = value
    return rows


def csv_rows(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_published(rows):
    """Reconcile valid counts and matches with all three stages' published tables."""
    original = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    cpu = original["local_judge"]["judge"]
    expected = [(PILOT, cpu["n"], cpu["n"] - cpu["errors"])]
    for row in csv_rows("judge_trials/metrics.csv"):
        if row["sample"] == "full" and row["condition"].endswith("_direct_0"):
            expected.append((row["model"], int(row["valid"]), int(row["matches"])))
    for row in csv_rows("ultra_panel/judges.csv"):
        if row["model"] != "GPT 3/5":
            expected.append(
                (row["model"], int(row["base_eligible"]), int(row["base_matches"]))
            )
    actual = {r["model"]: (r["valid"], r["valid"] - r["errors"]) for r in rows}
    if set(actual) != {name for name, _, _ in expected}:
        raise ValueError("Published and reconstructed panels differ")
    for name, valid, matches in expected:
        if actual[name] != (valid, matches):
            raise ValueError(f"Published counts differ for {name}")


def build():
    pairs = sample()
    choices = load_choices(pairs)
    main = table(choices, pairs, "all")
    check_published(main)
    for row in main:
        row["pilot_point_criteria"] = (
            row["valid"] >= 200
            and row["error_rate"] <= 0.30
            and row["errors"] <= row["length_errors"]
        )
    # sample() is sorted by pair hash. Retain the first pair before looking at scores.
    unique = {}
    for pair in pairs:
        unique.setdefault(pair.instruction, pair)
    subsets = {
        "one_per_instruction": list(unique.values()),
        "unequal_words": [p for p in pairs if length_choice(p.output_1, p.output_2)],
        "4:0": [p for p in pairs if p.agreement == "4:0"],
        "3:1": [p for p in pairs if p.agreement == "3:1"],
    }
    secondary = [
        row for key, group in subsets.items() for row in table(choices, group, key)
    ]
    return main, secondary


def main():
    primary, secondary = build()
    OUT.mkdir(exist_ok=True)
    for name, rows in (("primary", primary), ("subsets", secondary)):
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    print("Published first-presentation counts verified. Point criteria met by:")
    for row in primary:
        if row["pilot_point_criteria"]:
            print(row["model"], row["errors"], "/", row["valid"])


if __name__ == "__main__":
    main()
