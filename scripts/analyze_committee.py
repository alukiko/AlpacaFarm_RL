"""Replay joint decisions on 200 panel pairs and 273 non-overlapping Qwen questions."""

import csv
import json
import random
from collections import Counter, defaultdict
from statistics import quantiles

from analyze_trials import LABELS, by_pair, load_run
from analyze_ultra import GPT, NAMES, read_runs
from run_trials import CONFIRM, DEST, GIGA, MODELS, ROOT, sample
from alpacafarm_rl.analysis import wilson_interval
from alpacafarm_rl.panel import cascade, choice, cross_fit, fold_id, vote
from alpacafarm_rl.trial_stats import summarize, discordance

OUT = ROOT / "results" / "committee"
KEYS = ["ultra", *GIGA, *MODELS, *GPT]
MODELS_BY_KEY = NAMES | LABELS


def index(rows, pairs):
    # Check order, alignment and uniqueness before indexing by pair.
    stats = summarize(rows)
    aligned = by_pair(rows)
    if stats["base"]["total"] != len(pairs) or set(aligned) != {
        p.pair_id for p in pairs
    }:
        raise ValueError("Panel requires the same pairs for each judge")
    if any("swap" not in decisions for decisions in aligned.values()):
        raise ValueError("Missing swap record")
    return aligned


def tally(predictions, labels, presentations):
    """Report errors among accepted decisions, plus all abstentions separately."""
    if len(predictions) != len(labels) or not labels:
        raise ValueError("Nonempty paired predictions and human labels required")
    accepted = [i for i, d in enumerate(predictions) if d is not None]
    n = len(accepted)
    misses = sum(predictions[i] != labels[i] for i in accepted)
    return {
        "total": len(labels),
        "accepted": n,
        "correct": n - misses,
        "errors": misses,
        "review": len(labels) - n,
        "coverage": n / len(labels),
        "error": misses / n if n else None,
        "wilson95": wilson_interval(misses, n),
        "presentations": presentations,
    }


def position_controls(pairs):
    """Keep the original file order distinct from the positions the CPU pilot saw."""
    path = ROOT / "data/generated/local_judge_cpu_base.jsonl"
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if [r["pair_id"] for r in records] != [p.pair_id for p in pairs]:
        raise ValueError("Unexpected CPU pilot order")
    first_shown = [2 if r["presented_swapped"] else 1 for r in records]
    labels = [p.majority for p in pairs]
    return {
        "swapped": first_shown.count(2),
        "source_first": tally([1] * len(pairs), labels, 0),
        "presented_first": tally(first_shown, labels, 0),
    }


def compare_to_ultra(pairs, traces, key):
    """Conditional uncertainty for fixed out-of-fold predictions, one draw per question."""
    clusters = defaultdict(list)
    for pair, row in zip(pairs, traces, strict=True):
        if row[key] is None or row["ultra_base"] is None:
            continue
        outcome = int(row[key] == pair.majority) - int(
            row["ultra_base"] == pair.majority
        )
        clusters[" ".join(pair.instruction.split())].append(outcome)
    blocks = [(sum(values), len(values)) for values in clusters.values()]
    diff = [d for values in clusters.values() for d in values]
    wins, losses, p = discordance(diff)
    rng = random.Random(20261120)
    replicates = []
    for _ in range(5000):
        draw = rng.choices(blocks, k=len(blocks))
        replicates.append(sum(d for d, _ in draw) / sum(n for _, n in draw))
    cuts = quantiles(replicates, n=40, method="inclusive")
    return {
        "common": len(diff),
        "instructions": len(blocks),
        "only_panel": wins,
        "only_ultra": losses,
        "agreement_delta": sum(diff) / len(diff),
        "cluster_interval": [cuts[0], cuts[-1]],
        "mcnemar_raw": p,
    }


def best_single(initial, labels, folds):
    """Pick a judge on the training questions only. Count missing votes as zero hits."""
    winners = {}
    for held_out in sorted(set(folds)):
        hits = [0] * len(KEYS)
        for row, y, f in zip(initial, labels, folds, strict=True):
            if f == held_out:
                continue
            for j, signed in enumerate(row):
                hits[j] += choice(signed) == y
        # A tie is decided alphabetically and never by the held-out scores.
        winners[held_out] = min(range(len(KEYS)), key=lambda j: (-hits[j], KEYS[j]))
    return winners


def panel(pairs):
    runs, _ = read_runs(pairs)
    for k in MODELS:
        runs[k] = load_run(DEST / f"{k}_direct_0.jsonl", pairs)
    data = [index(runs[k], pairs) for k in KEYS]
    votes, initial, folds, labels = [], [], [], []
    for p in pairs:
        answers = [model[p.pair_id] for model in data]
        votes.append(tuple(vote(d["base"], d["swap"]) for d in answers))
        initial.append(tuple(vote(d["base"], d["base"]) for d in answers))
        folds.append(fold_id(p.instruction))
        labels.append(p.majority)

    scores, weights = cross_fit(votes, labels, folds)
    first_scores, _ = cross_fit(initial, labels, folds)
    leaders = best_single(initial, labels, folds)
    n = len(pairs)
    m = len(KEYS)
    methods, traces = {}, []

    def record(name, predictions, cost):
        methods[name] = tally(predictions, labels, cost)

    record("ultra", [choice(v[0]) for v in initial], n)
    record(
        "selected_oof",
        [choice(v[leaders[f]]) for v, f in zip(initial, folds, strict=True)],
        n,
    )
    record("stacked_one_order_oof", list(map(choice, first_scores)), n * m)
    record("majority_one_order", [choice(sum(v)) for v in initial], n * m)
    record("ultra_stable", [choice(v[0]) for v in votes], 2 * n)
    record("majority_stable", [choice(sum(v)) for v in votes], n * m * 2)
    record("stacked_oof", list(map(choice, scores)), n * m * 2)
    for margin in range(1, m):
        outputs = [cascade(v, margin) for v in votes]
        record(f"cascade_{margin}", [d for d, _ in outputs], sum(c for _, c in outputs))

    for i, p in enumerate(pairs):
        traces.append(
            {
                "id": i + 1,
                "pair_id": p.pair_id,
                "fold": folds[i],
                "group": p.agreement,
                "human": p.majority,
                "ultra_base": choice(initial[i][0]),
                "selected_oof": choice(initial[i][leaders[folds[i]]]),
                "stacked_one_order_oof": choice(first_scores[i]),
                "majority_one_order": choice(sum(initial[i])),
                "majority_stable": choice(sum(votes[i])),
                "stacked_oof": choice(scores[i]),
                "oof_logit": round(scores[i], 9),
                "cascade_3": cascade(votes[i], 3)[0],
                **dict(zip(KEYS, votes[i], strict=True)),
            }
        )
    all_agree = [i for i, v in enumerate(votes) if abs(sum(v)) == m]
    return {
        "models": {k: MODELS_BY_KEY[k] for k in KEYS},
        "fold_sizes": dict(sorted(Counter(folds).items())),
        "leaders": {f: KEYS[j] for f, j in leaders.items()},
        "oof_weights": {f: [round(w, 9) for w in ws] for f, ws in weights.items()},
        "methods": methods,
        "unanimous_both_orders": {
            "n": len(all_agree),
            "disagree_with_people": [
                i + 1 for i in all_agree if choice(votes[i][0]) != labels[i]
            ],
        },
        "against_ultra_first": {
            key: compare_to_ultra(pairs, traces, key)
            for key in ("majority_one_order", "stacked_oof", "cascade_3")
        },
    }, traces


def two_prompts(pairs, confirmation):
    directory = CONFIRM if confirmation else DEST
    columns = []
    for prompt in ("direct", "rubric"):
        source = directory / f"q4_{prompt}_0.jsonl"
        rows = load_run(source, pairs, confirmation=confirmation)
        decisions = index(rows, pairs)
        if any(
            d[mode] is None for d in decisions.values() for mode in ("base", "swap")
        ):
            raise ValueError("Four-vote counts assume complete decisions")
        columns.append(
            [
                vote(decisions[p.pair_id]["base"], decisions[p.pair_id]["swap"])
                for p in pairs
            ]
        )
    direct, rubric = columns
    labels = [p.majority for p in pairs]
    votes = list(zip(direct, rubric, strict=True))
    n = len(pairs)
    return {
        "direct_stable": tally(list(map(choice, direct)), labels, 2 * n),
        "rubric_stable": tally(list(map(choice, rubric)), labels, 2 * n),
        "all_four": tally(
            [choice(d) if d == r else None for d, r in votes], labels, 4 * n
        ),
        "at_least_three": tally([choice(d + r) for d, r in votes], labels, 4 * n),
        "direct_then_rubric": tally(
            [cascade(v, 1)[0] for v in votes], labels, 2 * (n + direct.count(0))
        ),
    }


def build():
    pairs = sample()
    extra = sample(confirmation=True)
    if {p.instruction for p in pairs} & {p.instruction for p in extra}:
        raise ValueError("Repeated instruction across panels")
    report, traces = panel(pairs)
    report["position_controls"] = position_controls(pairs)
    report["qwen_main"] = two_prompts(pairs, False)
    report["qwen_other_questions"] = two_prompts(extra, True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(traces[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(traces)
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


if __name__ == "__main__":
    report = build()
    for part in ("methods", "qwen_main", "qwen_other_questions"):
        print(part, "matches/accepted", "review", "presentations")
        for name, row in report[part].items():
            print(
                name,
                f"{row['correct']}/{row['accepted']}",
                row["review"],
                row["presentations"],
            )
