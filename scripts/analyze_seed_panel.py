"""Separate order sensitivity and seed sensitivity without treating seeds as independent tasks."""

import csv
import hashlib
import json
from itertools import combinations, product
from statistics import mean

from analyze_trials import LABELS, by_pair, load_run
from run_seed_panel import CONTROL_SEED, DEST, MODELS, SEEDS, SIZE, STRATEGIES, TEMPS
from run_trials import DEST as ARCHIVE, MODELS as TAGS, ROOT, presented, sample
from alpacafarm_rl.data import sha256_file
from alpacafarm_rl.trial_stats import bootstrap_interval, summarize

OUT = ROOT / "results/judge_panel"
ORDERS = ("base", "swap")


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_run(path, pairs, model, method, temp, seed):
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    pairs_by_id = {p.pair_id: p for p in pairs}
    expected = set(product(pairs_by_id, ORDERS))
    if (
        len(rows) != len(expected)
        or {(r["pair_id"], r["mode"]) for r in rows} != expected
    ):
        raise ValueError(f"Incomplete or duplicated rows in {path}")
    metadata = dict(
        alias=model,
        provider="ollama",
        model=TAGS[model],
        temperature=temp,
        strategy=method,
        seed=seed,
        fixed_seed=seed,
        format="schema",
        context=4096,
        max_tokens=24,
        digest=rows[0]["digest"],
        version=rows[0]["version"],
    )
    for row in rows:
        if not all(row.get(k) == v for k, v in metadata.items()):
            raise ValueError(f"Mismatched model, seed or settings in {path}")
        pair = pairs_by_id[row["pair_id"]]
        prompt, swapped = presented(pair, row["mode"], method)
        if (row["human_majority"], row["group"], row["presented_swapped"]) != (
            pair.majority,
            pair.agreement,
            swapped,
        ):
            raise ValueError(f"Bad reference or order in {path}")
        if hashlib.sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Bad prompt in {path}")
    stats = summarize(rows)
    if stats["swap"]["n"] != len(pairs):
        raise ValueError(
            f"Missing choice in {path}. Review before scoring the five-seed vote."
        )
    return by_pair(rows), stats, metadata


def item_metrics(a, b, truth):
    """Both arrays identify original texts in the same seed order."""
    n = len(a)
    if (
        not n
        or n != len(b)
        or n % 2 == 0
        or n < 3
        or any(v not in (1, 2) for v in a + b)
    ):
        raise ValueError(
            "An odd number of at least three complete seed pairs is required"
        )
    base_vote = 1 if a.count(1) > n // 2 else 2
    swap_vote = 1 if b.count(1) > n // 2 else 2
    seed_misses = sum(u != v for seq in (a, b) for u, v in combinations(seq, 2))
    order_misses = sum(u != v for u, v in zip(a, b, strict=True))
    return {
        "base_accuracy": a.count(truth) / n,
        "balanced_accuracy": (a + b).count(truth) / (2 * n),
        "order_misses": order_misses,
        "order_rate": order_misses / n,
        "seed_misses": seed_misses,
        "seed_rate": seed_misses / (n * (n - 1)),
        "variable_base": int(len(set(a)) > 1),
        "variable_either": int(len(set(a)) > 1 or len(set(b)) > 1),
        "always_flip": int(order_misses == n),
        "always_same_slot": int(len(set(a)) == 1 and order_misses == n),
        "unanimous_text": int(len(set(a + b)) == 1),
        "vote_base": base_vote,
        "vote_swap": swap_vote,
        "vote_base_correct": int(base_vote == truth),
        "vote_flips": int(base_vote != swap_vote),
        "vote_stable_correct": int(base_vote == swap_vote == truth),
        "vote_balanced": ((base_vote == truth) + (swap_vote == truth)) / 2,
    }


def interval(delta):
    return {"delta": mean(delta), "paired_95": bootstrap_interval(delta)}


def summarize_seeds(items):
    n = len(items)

    def total(key):
        return sum(x[key] for x in items)

    def average(key):
        return mean(x[key] for x in items)

    return {
        "pairs": n,
        "calls": n * len(SEEDS) * 2,
        "base_agreement": average("base_accuracy"),
        "balanced": average("balanced_accuracy"),
        "order_flips": total("order_misses"),
        "order_checks": n * len(SEEDS),
        "order_rate": average("order_rate"),
        "seed_changes": total("seed_misses"),
        "seed_checks": n * len(SEEDS) * (len(SEEDS) - 1),
        "seed_rate": average("seed_rate"),
        "varied_in_base": total("variable_base"),
        "varied_in_either": total("variable_either"),
        "flipped_at_all_seeds": total("always_flip"),
        "same_slot_all_calls": total("always_same_slot"),
        "same_text_all_calls": total("unanimous_text"),
        "vote_base_matches": total("vote_base_correct"),
        "vote_balanced": average("vote_balanced"),
        "vote_flips": total("vote_flips"),
        "vote_stable": n - total("vote_flips"),
        "vote_stable_correct": total("vote_stable_correct"),
        "order_minus_seed": interval([x["order_rate"] - x["seed_rate"] for x in items]),
        "vote_minus_single": interval(
            [x["vote_balanced"] - x["balanced_accuracy"] for x in items]
        ),
    }


def condition(model, method, temp, pairs, files):
    seeds, individual, identity = {}, [], set()
    for seed in SEEDS:
        path = DEST / str(seed) / f"{model}_{method}_{temp:g}.jsonl"
        files.append(path)
        decisions, stats, meta = read_run(path, pairs, model, method, temp, seed)
        identity.add((meta["digest"], meta["version"]))
        seeds[seed] = decisions
        b, s = stats["base"], stats["swap"]
        individual.append(
            {
                "model": LABELS[model],
                "method": method,
                "temperature": temp,
                "seed": seed,
                "n": b["n"],
                "base_matches": b["matches"],
                "swap_matches": s["matches"],
                "flips": s["flips"],
                "first_twice": s["first_on_flip"],
                "second_twice": s["second_on_flip"],
                "flip_rate": s["flip_rate"],
                "balanced": (b["matches"] + s["matches"]) / (2 * s["n"]),
            }
        )
    if len(identity) != 1:
        raise ValueError("Mixed model versions")
    items = []
    for i, pair in enumerate(pairs, 1):
        a, b = ([seeds[seed][pair.pair_id][mode] for seed in SEEDS] for mode in ORDERS)
        items.append(
            {
                "id": i,
                "pair_id": pair.pair_id,
                "model": LABELS[model],
                "method": method,
                "temperature": temp,
                "truth": pair.majority,
                "base_text_ids": " ".join(map(str, a)),
                "swap_text_ids": " ".join(map(str, b)),
                **item_metrics(a, b, pair.majority),
            }
        )
    digest, version = identity.pop()
    record = {
        "model": LABELS[model],
        "method": method,
        "temperature": temp,
        "digest": digest,
        "version": version,
        "by_seed": individual,
        **summarize_seeds(items),
    }
    return record, items, seeds


def name(alias, method, temp):
    return f"{alias}_{method}_{temp:g}"


def compare_repeat(decisions, repeated):
    """Audit the rerun separately so that the five seeds keep equal weight."""
    if decisions.keys() != repeated.keys():
        raise ValueError("Mismatched control sample")
    changes = {
        mode: [
            pid for pid, row in decisions.items() if row[mode] != repeated[pid][mode]
        ]
        for mode in ORDERS
    }
    return {
        "n": len(decisions) * len(ORDERS),
        "changed": sum(map(len, changes.values())),
        "changed_pairs": changes,
    }


def build():
    pairs = sample()
    conditions = {}
    items = {}
    files = []
    controls = {}
    repeats = {}
    for model, method, temp in product(MODELS, STRATEGIES, TEMPS):
        key = name(model, method, temp)
        summary, details, seeds = condition(model, method, temp, pairs[:SIZE], files)
        conditions[key] = summary
        items[key] = details
        path = DEST / f"repeat_{CONTROL_SEED}" / f"{key}.jsonl"
        files.append(path)
        again, _, meta = read_run(path, pairs[:SIZE], model, method, temp, CONTROL_SEED)
        if any(meta[k] != summary[k] for k in ("digest", "version")):
            raise ValueError("Control ran on a different backend")
        repeats[key] = compare_repeat(seeds[CONTROL_SEED], again)
        if temp == 0.7:
            # Independent repeat of 42/base and 43/repeat + 43/swap from the earlier study.
            path = ARCHIVE / f"{key}.jsonl"
            files.append(path)
            old = load_run(path, pairs)
            if any(
                r["digest"] != summary["digest"] or r["version"] != summary["version"]
                for r in old
            ):
                raise ValueError("Archived model version changed")
            archive = by_pair(old)
            controls[key] = {}
            for seed, earlier, current in [
                (42, "base", "base"),
                (43, "repeat", "base"),
                (43, "swap", "swap"),
            ]:
                changed = sum(
                    archive[p.pair_id][earlier] != seeds[seed][p.pair_id][current]
                    for p in pairs[:SIZE]
                )
                controls[key][f"{seed}_{current}"] = {"changed": changed, "n": SIZE}
    differences = {}
    for alias in MODELS:
        if (
            len(
                {
                    (v["digest"], v["version"])
                    for v in conditions.values()
                    if v["model"] == LABELS[alias]
                }
            )
            != 1
        ):
            raise ValueError("Mixed backends across conditions")
        contrasts = [(name(alias, m, 1.2), name(alias, m, 0.7)) for m in STRATEGIES]
        contrasts.extend(
            (name(alias, "rubric", t), name(alias, "direct", t)) for t in TEMPS
        )
        for left, right in contrasts:
            diff = {}
            for metric in ("seed_rate", "order_rate", "balanced_accuracy"):
                diff[metric] = interval(
                    [
                        x[metric] - y[metric]
                        for x, y in zip(items[left], items[right], strict=True)
                    ]
                )
            differences[f"{left} - {right}"] = diff
    data = {
        "seeds": SEEDS,
        "size": SIZE,
        "conditions": conditions,
        "contrasts": differences,
        "historical_controls": controls,
        "repeat_seed": CONTROL_SEED,
        "repeat_controls": repeats,
        "files": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in sorted(files)
        },
    }
    write_csv(
        "seed_by_run.csv",
        [row for value in conditions.values() for row in value["by_seed"]],
    )
    write_csv("seed_by_pair.csv", [row for lst in items.values() for row in lst])
    write_csv(
        "seed_overview.csv",
        [
            {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
            for row in conditions.values()
        ],
    )
    (OUT / "seeds.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return data


if __name__ == "__main__":
    result = build()
    for key, c in result["conditions"].items():
        print(
            key,
            c["calls"],
            "flip",
            c["order_rate"],
            "seed",
            c["seed_rate"],
            "balanced",
            c["balanced"],
        )
