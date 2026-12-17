"""Reproduce the Ultra and five-GPT comparison from saved, blinded decisions."""

import csv
import json
from collections import Counter

from analyze_gpt_panel import align, describe, load_ballots
from analyze_trials import by_pair, condition_summary, contrast, load_run
from blind_packets import BALLOTS, JUDGES, MODES, fingerprints
from run_trials import DEST, GIGA, GIGA_MODELS, ROOT, SOURCE_SHA, sample
from run_ultra import DATA
from alpacafarm_rl.data import sha256_file

OUT = ROOT / "results" / "ultra_panel"
ADDED = {"astra": "gpt-6.3-astra", "astra62": "gpt-6.2-astra", "luna6": "gpt-6-luna"}
GPT = {**ADDED, **JUDGES}
NAMES = {**GPT, "ultra": GIGA_MODELS["ultra"], **GIGA, "vote": "GPT 3/5"}
COMPARISONS = [
    ("ultra", "light"),
    ("ultra", "pro"),
    ("ultra", "g2"),
    ("ultra", "astra"),
    ("astra", "astra62"),
    ("luna6", "luna"),
    ("vote", "astra"),
    ("vote", "luna"),
]


def majority(choices):
    """Require three actual votes for a text. Missing votes do not lower the threshold."""
    if len(choices) != 5 or any(v not in (1, 2, None) for v in choices):
        raise ValueError("Expected five votes or explicit abstentions")
    return next((v for v in (1, 2) if choices.count(v) >= 3), None)


def holm(values):
    """Holm step-down adjustment for a single family of paired tests."""
    if any(not 0 <= v <= 1 for v in values):
        raise ValueError("Invalid p-value")
    adjusted = [0.0] * len(values)
    last = 0.0
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        last = min(1.0, max(last, (len(values) - rank) * values[i]))
        adjusted[i] = last
    return adjusted


def vote_panel(runs, pairs):
    # All five models saw the same orientation in each session.
    positions = {
        key: {(r["pair_id"], r["mode"]): r["choice_presented"] for r in runs[key]}
        for key in GPT
    }
    rows = []
    for mode in MODES:
        for i, pair in enumerate(pairs, 1):
            votes = [positions[key][pair.pair_id, mode] for key in GPT]
            choice = majority(votes)
            rows.append(
                {
                    "provider": "derived",
                    "model": NAMES["vote"],
                    "id": i,
                    "support": votes.count(choice) if choice else 0,
                    "valid_votes": 5 - votes.count(None),
                    **align(pair, mode, choice),
                }
            )
    return rows


def consensus(rows):
    decisions = by_pair(rows)
    groups = {}
    for support in (3, 4, 5):
        base = [
            r
            for r in rows
            if r["mode"] == "base" and r["support"] == support and r["valid_votes"] == 5
        ]
        paired = [r for r in base if decisions[r["pair_id"]]["swap"] is not None]
        groups[str(support)] = {
            "n": len(base),
            "matches": sum(r["choice_aligned"] == r["human_majority"] for r in base),
            "paired": len(paired),
            "flips": sum(
                r["choice_aligned"] != decisions[r["pair_id"]]["swap"] for r in paired
            ),
        }
    return groups


def read_runs(pairs):
    paths = [BALLOTS / f"{alias}_{i}.txt" for alias in GPT for i in (1, 2, 3)]
    runs = {k: load_ballots(k, pairs, judges=GPT, allow_missing=True) for k in GPT}
    for alias in ("ultra", *GIGA):
        path = (DATA if alias == "ultra" else DEST) / f"{alias}_direct_0.jsonl"
        rows = load_run(path, pairs)
        repeat = len(pairs) if alias == "ultra" else 50
        if Counter(row["mode"] for row in rows) != {
            "base": len(pairs),
            "swap": len(pairs),
            "repeat": repeat,
        }:
            raise ValueError(f"Incomplete run for {alias}")
        if len({r["version"] for r in rows}) != 1:
            raise ValueError(f"Mixed versions for {alias}")
        paths.append(path)
        runs[alias] = rows
    runs["vote"] = vote_panel(runs, pairs)
    return runs, paths


def compare(runs):
    results = {f"{a}-{b}": contrast(runs[a], runs[b]) for a, b in COMPARISONS}
    for metric in ("mcnemar_p", "flip_mcnemar_p"):
        adjusted = holm([row[metric] for row in results.values()])
        for row, value in zip(results.values(), adjusted, strict=True):
            row[metric + "_holm"] = value
    return results


def overview(key, result):
    stats = result["stats"]
    b, s, r = (stats[m] for m in MODES)
    return {
        "model": NAMES[key],
        "base_eligible": b["n"],
        "base_matches": b["matches"],
        "base_rate": b["agreement"],
        "both_orders_n": s["n"],
        "balanced_rate": s["balanced"],
        "swap_changes": s["flips"],
        "swap_rate": s["flip_rate"],
        "first_twice": s["first_on_flip"],
        "second_twice": s["second_on_flip"],
        "repeat_n": r["n"],
        "repeat_changes": r["flips"],
        "repeat_rate": r["flip_rate"],
        "stable_n": s["stable"],
        "stable_matches": s["stable_matches"],
        "stable_agreement": s["stable_agreement"],
        "swap_vs_repeat_p": result["swap_vs_repeat"]["p"],
        "swap_vs_repeat_holm": result["swap_vs_repeat"].get("p_holm"),
    }


def save_table(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build():
    pairs = sample()
    indices = {pair.pair_id: i for i, pair in enumerate(pairs, 1)}
    runs, paths = read_runs(pairs)
    results = {}
    for key, rows in runs.items():
        first = [r for r in rows if indices[r["pair_id"]] <= 50]
        results[key] = {
            "name": NAMES[key],
            "provider": rows[0]["provider"],
            "version": rows[0].get("version"),
            "first50": condition_summary(first),
            **describe(rows, pairs),
        }
    judges = [results[k]["swap_vs_repeat"] for k in NAMES if k != "vote"]
    for row, value in zip(judges, holm([r["p"] for r in judges]), strict=True):
        row["p_holm"] = value
    choices = [
        {
            "model": NAMES[k],
            "id": indices[r["pair_id"]],
            "pair_id": r["pair_id"],
            "mode": r["mode"],
            "human_majority": r["human_majority"],
            "group": r["group"],
            "presented_swapped": r["presented_swapped"],
            "choice_presented": r["choice_presented"],
            "choice_aligned": r["choice_aligned"],
            "valid_votes": r.get("valid_votes"),
            "support": r.get("support"),
        }
        for k, rows in runs.items()
        for r in rows
    ]
    report = {
        "sample": len(pairs),
        "source_sha256": SOURCE_SHA,
        "new_gpt": list(ADDED.values()),
        "gpt_effort": "medium",
        "gpt_sessions_per_model": 3,
        "new_gpt_attempted": sum(len(runs[k]) for k in ADDED),
        "new_gpt_valid": sum(
            r["choice_aligned"] is not None for k in ADDED for r in runs[k]
        ),
        "ultra_calls": len(runs["ultra"]),
        "ultra_tokens": {
            key: sum(r[key] for r in runs["ultra"])
            for key in ("input_tokens", "output_tokens")
        },
        "missing": [
            {k: r[k] for k in ("model", "id", "mode")}
            for r in choices
            if r["choice_aligned"] is None
        ],
        "judges": results,
        "comparisons": compare(runs),
        "support": consensus(runs["vote"]),
        "packet_sha256": {v: fingerprints(pairs, v) for v in ("A", "B")},
        "files": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths},
    }
    OUT.mkdir(exist_ok=True, parents=True)
    save_table("judges.csv", [overview(k, r) for k, r in results.items()])
    save_table("decisions.csv", choices)
    (OUT / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    data = build()
    for key, result in data["judges"].items():
        s = result["stats"]
        print(
            key,
            s["base"]["matches"],
            s["base"]["n"],
            s["swap"]["flips"],
            s["repeat"]["flips"],
        )
    print("Missing", data["missing"])
    print("Vote support", data["support"])
