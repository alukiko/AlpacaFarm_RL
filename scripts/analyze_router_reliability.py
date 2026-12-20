"""Offline agreement, order stability and error AUC from the RouterAI journal.

router50 counts each complete pair/seed block once for that model. router43
keeps seeds shared by all models and gives each pair equal weight. All rates
are fractions. The reference for an error is the first (base) presentation.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from statistics import mean, median

from analyze_reliability import error_auc
from run_trials import ROOT, presented, sample

SOURCE = ROOT / "experiments/routerai_temperature"
OUTPUT = ROOT / "results/reliability"
TEMPS = (0.7, 1.2)
STRATEGIES = ("direct", "rubric")
SEEDS = (11, 23, 42, 43, 101)
METRICS = ("a", "s", "auc", "human")


def load_blocks(pairs, routes):
    """Validate labels, ordering and uniqueness before dropping incomplete blocks."""
    blocks = defaultdict(dict)
    with gzip.open(SOURCE / "journal.jsonl.gz", "rt", encoding="utf-8") as f:
        for record in map(json.loads, f):
            model, pid, seed = record["model"], record["pair_id"], record["seed"]
            pair = pairs[pid]
            strategy, mode = record["strategy"], record["mode"]
            key = record["temperature"], strategy, mode
            block = blocks[model, pid, seed]
            slot = record["choice_presented"]
            _, swap = presented(pair, mode, strategy)
            choice = 3 - slot if slot and swap else slot
            if (
                key in block
                or record["status"] != 200
                or record["route"] != routes[model]
                or record["human_majority"] != pair.majority
                or record["agreement"] != pair.agreement
                or record["presented_swapped"] != swap
                or slot not in (1, 2, None)
                or record["choice_aligned"] != choice
            ):
                raise ValueError(
                    f"Invalid or duplicate record: {model}, {pid}, {seed}, {key}"
                )
            block[key] = choice
    expected = set(product(TEMPS, STRATEGIES, ("base", "swap")))
    if set(blocks) != set(product(routes, pairs, SEEDS)) or any(
        set(block) != expected for block in blocks.values()
    ):
        raise ValueError("Unexpected RouterAI experiment grid")
    return {key: block for key, block in blocks.items() if all(block.values())}


def common_seeds(pairs, models, blocks):
    shared = {
        pid: [s for s in SEEDS if all((m, pid, s) in blocks for m in models)]
        for pid in pairs
    }
    return {pid: seeds for pid, seeds in shared.items() if len(seeds) >= 3}


def score(pairs, blocks, model, temp, strategy, seeds_by_pair, *, equal_pairs):
    wrong, changed, weights = [], [], []
    correct = human = errors = caught = stable = 0.0
    for pid, seeds in seeds_by_pair.items():
        pair = pairs[pid]
        for seed in seeds:
            weight = 1 / len(seeds) if equal_pairs else 1
            block = blocks[model, pid, seed]
            ab, ba = (block[temp, strategy, order] for order in ("base", "swap"))
            miss, flip = ab != pair.majority, ab != ba
            wrong.append(miss)
            changed.append(flip)
            weights.append(weight)
            correct += weight * ((ab == pair.majority) + (ba == pair.majority)) / 2
            # With 4:0 or 3:1, leaving one person out preserves the winner.
            human += weight * max(pair.votes_1, pair.votes_2) / pair.n_votes
            stable += weight * (not flip)
            errors += weight * miss
            caught += weight * (miss and flip)
    total = sum(weights)
    auc = error_auc(wrong, changed, weights)
    if auc is None:
        raise ValueError(f"Missing error class: {model}, {temp}, {strategy}")
    return dict(
        a=correct / total,
        s=stable / total,
        auc=auc,
        human=human / total,
        errors=errors / total,
        caught=caught / total,
    )


def aggregate(rows, statistic=mean, keys=METRICS):
    return {k: statistic(r[k] for r in rows) for k in keys}


def review(row):
    """For the summary, pool equal-weight model rates before conditioning."""
    flagged = 1 - row["s"]
    caught, errors = row["caught"], row["errors"]
    return dict(
        review_share=flagged,
        error_coverage=caught / errors,
        risk_changed=caught / flagged,
        risk_stable=(errors - caught) / row["s"],
    )


def analyze():
    pairs = {p.pair_id: p for p in sample()[:50]}
    routes = json.loads((SOURCE / "routes.json").read_text(encoding="utf-8"))
    blocks = load_blocks(pairs, routes)
    shared = common_seeds(pairs, routes, blocks)
    full, full_summary, common, common_summary = [], [], [], []
    for temp in TEMPS:
        rows = []
        for m in routes:
            used = {p: [s for s in SEEDS if (m, p, s) in blocks] for p in pairs}
            # Average the two prompt-specific AUCs, not their pooled confusion matrix.
            scores = [
                score(pairs, blocks, m, temp, tag, used, equal_pairs=False)
                for tag in STRATEGIES
            ]
            rows.append(
                dict(
                    model=m,
                    temperature=temp,
                    n_pairs=sum(map(bool, used.values())),
                    n_blocks=sum(map(len, used.values())),
                    **aggregate(scores),
                )
            )
        full.extend(rows)
        for func in (mean, median):
            full_summary.append(
                dict(temperature=temp, statistic=func.__name__, **aggregate(rows, func))
            )

    for tag, temp in product(STRATEGIES, TEMPS):
        setting = dict(
            strategy=tag,
            temperature=temp,
            n_pairs=len(shared),
            blocks_per_model=sum(map(len, shared.values())),
        )
        scores = []
        for m in routes:
            row = score(pairs, blocks, m, temp, tag, shared, equal_pairs=True)
            scores.append(row)
            common.append(
                dict(model=m, **setting, **{k: row[k] for k in METRICS}, **review(row))
            )
        pooled = aggregate(scores, keys=(*METRICS, "errors", "caught"))
        common_summary.append(dict(**setting, **aggregate(scores), **review(pooled)))

    return {
        "router50": full,
        "router50_summary": full_summary,
        "router43": common,
        "router43_summary": common_summary,
    }


def main():
    results = analyze()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: round(v, 10) if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )


if __name__ == "__main__":
    main()
