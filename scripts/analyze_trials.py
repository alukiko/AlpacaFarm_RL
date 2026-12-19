"""Rebuild the paired multi-model study offline. No credentials or model calls."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from run_trials import (
    CONFIRM,
    DEST,
    GIGA,
    GIGA_MODELS,
    MODELS,
    ROOT,
    SOURCE_SHA,
    presented,
    sample,
)

from alpacafarm_rl.analysis import length_choice, wilson_interval
from alpacafarm_rl.data import sha256_file
from alpacafarm_rl.trial_stats import bootstrap_interval, discordance, paired, summarize

OUTPUT = ROOT / "results/judge_trials"
LABELS = {
    "q4": "Qwen3 4B",
    "vl2": "Qwen3-VL 2B",
    "vl4": "Qwen3-VL 4B",
    "llava": "LLaVA 7B",
    **GIGA,
}
REFERENCE = "q4_direct_0"


def load_run(path: Path, pairs, *, confirmation=False):
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"Empty run: {path.name}")
    head = rows[0]
    alias, strategy, temp = head["alias"], head["strategy"], head["temperature"]
    if path.stem != f"{alias}_{strategy}_{temp:g}":
        raise ValueError(f"Wrong condition name: {path}")
    provider = "gigachat" if alias in GIGA_MODELS else "ollama"
    model = (GIGA_MODELS | MODELS)[alias]
    ids = {p.pair_id: p for p in pairs}
    fixed = (
        "alias",
        "strategy",
        "temperature",
        "format",
        "max_tokens",
        "digest",
        "context",
    )
    for row in rows:
        if any(row.get(k) != head.get(k) for k in fixed):
            raise ValueError(f"Mixed configurations in {path}")
        if row["provider"] != provider or row["model"] != model:
            raise ValueError(f"Unexpected model in {path}")
        pair = ids[row["pair_id"]]
        prompt, swap = presented(pair, row["mode"], strategy)
        if row["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError(f"Prompt mismatch in {path}")
        if (row["human_majority"], row["group"], row["presented_swapped"]) != (
            pair.majority,
            pair.agreement,
            swap,
        ):
            raise ValueError(f"Incorrect alignment or labels in {path}")
        seed = 43 if temp > 0 and row["mode"] != "base" else 42
        if row["seed"] != (seed if provider == "ollama" else None):
            raise ValueError(f"Unexpected seed in {path}")
    size = sum(r["mode"] == "base" for r in rows)
    if size not in ((len(pairs),) if confirmation else (50, 200)):
        raise ValueError(f"Incomplete run {path.name}: {size} base decisions")
    n_repeat = sum(r["mode"] == "repeat" for r in rows)
    if n_repeat not in ((0,) if confirmation else (50, size)):
        raise ValueError(f"Incomplete control run in {path.name}")
    for mode, n in [("base", size), ("swap", size), ("repeat", n_repeat)]:
        if {r["pair_id"] for r in rows if r["mode"] == mode} != set(list(ids)[:n]):
            raise ValueError(f"Incomplete {mode} run in {path.name}")
    return rows


def by_pair(rows):
    decisions = defaultdict(dict)
    for r in rows:
        decisions[r["pair_id"]][r["mode"]] = r["choice_aligned"]
    return decisions


def pair_scores(rows):
    """Score each pair once, averaging the two orders within the pair."""
    truth = {r["pair_id"]: r["human_majority"] for r in rows}
    scores = {}
    for key, d in by_pair(rows).items():
        a, b = d.get("base"), d.get("swap")
        if a is None or b is None:
            continue
        scores[key] = {
            "balanced": ((a == truth[key]) + (b == truth[key])) / 2,
            "flip": int(a != b),
            "base": int(a == truth[key]),
        }
    return scores


def condition_summary(rows):
    stats = summarize(rows)
    swap = stats["swap"]
    # A changed binary decision is right in exactly one of the two orders.
    swap["balanced"] = (
        (swap["stable_matches"] + swap["flips"] / 2) / swap["n"] if swap["n"] else None
    )
    if rows[0]["provider"] == "ollama" and rows[0]["temperature"] == 0:
        stats["matched_seed"] = dict(swap)
    elif rows[0]["provider"] == "ollama" and stats["repeat"]["total"]:
        # At T > 0 repeat/swap share a seed, whereas base/swap do not.
        same_seed = [
            dict(r, mode="base") if r["mode"] == "repeat" else r
            for r in rows
            if r["mode"] != "base"
        ]
        stats["matched_seed"] = summarize(same_seed)["swap"]
    return stats


def contrast(a, b):
    """Test base agreement and order flips separately, each on its valid pairs."""
    out = paired(a, b)
    x, y = pair_scores(a), pair_scores(b)
    ids = sorted(x.keys() & y.keys())
    out["paired_orders_n"] = len(ids)
    for key in ["balanced", "flip"]:
        delta = [x[k][key] - y[k][key] for k in ids]
        out[key + "_delta"] = mean(delta) if delta else None
        out[key + "_95"] = bootstrap_interval(delta)
        if key == "flip":
            a_only, b_only, p = discordance(delta)
            out["flip_a_only"] = a_only
            out["flip_b_only"] = b_only
            out["flip_mcnemar_p"] = p
    return out


def length_baseline(pairs):
    result = {}
    for p in pairs:
        choice = length_choice(p.output_1, p.output_2)
        result[p.pair_id] = {"base": choice, "swap": choice}
    return result


def compare_length(rows, pairs):
    """Compare agreement in the base order, counting equal word counts as misses."""
    decisions = by_pair(rows)
    differences = []
    judge_matches = length_matches = ties = 0
    for pair in pairs:
        choice = decisions.get(pair.pair_id, {}).get("base")
        if choice is None:
            continue
        longer = length_choice(pair.output_1, pair.output_2)
        ties += int(longer == 0)
        judge_matches += int(choice == pair.majority)
        length_matches += int(longer == pair.majority)
        differences.append((choice == pair.majority) - (longer == pair.majority))
    judge_only, length_only, p = discordance(differences)
    return {
        "n": len(differences),
        "judge_matches": judge_matches,
        "length_matches": length_matches,
        "ties_counted_as_misses": ties,
        "judge_only": judge_only,
        "length_only": length_only,
        "mcnemar_p": p,
        "delta": mean(differences) if differences else None,
        "bootstrap_95": bootstrap_interval(differences),
    }


def cascade(pairs, primary, backup=None):
    """Keep stable answers only. A second judge sees only unresolved pairs."""
    accepted = correct = rescued = rescue_correct = 0
    for pair in pairs:
        key = pair.pair_id
        d = primary[key]
        chosen = d["base"] if d["base"] == d["swap"] else None
        if chosen is None and backup is not None:
            b = backup[key]
            if b["base"] is not None and b["base"] == b["swap"]:
                chosen = b["base"]
                rescued += 1
                rescue_correct += int(chosen == pair.majority)
        if chosen is not None:
            accepted += 1
            correct += int(chosen == pair.majority)
    return {
        "total": len(pairs),
        "accepted": accepted,
        "correct": correct,
        "wrong": accepted - correct,
        "abstained": len(pairs) - accepted,
        "coverage": accepted / len(pairs),
        "agreement": correct / accepted if accepted else None,
        "wilson_95": wilson_interval(correct, accepted),
        "rescued": rescued,
        "rescue_correct": rescue_correct,
    }


def committee(pairs, judges):
    """Each judge casts one vote if both orders select the same text. Abstain on ties."""
    votes = {}
    for p in pairs:
        ballots = [judge[p.pair_id] for judge in judges]
        stable = [x["base"] for x in ballots if x["base"] == x["swap"] and x["base"]]
        margin = stable.count(1) - stable.count(2)
        chosen = 1 if margin > 0 else 2 if margin < 0 else None
        votes[p.pair_id] = {"base": chosen, "swap": chosen}
    return cascade(pairs, votes)


def confirm_prompts():
    pairs = sample(confirmation=True)
    paths = {name: CONFIRM / f"q4_{name}_0.jsonl" for name in ("direct", "rubric")}
    runs = {
        name: load_run(path, pairs, confirmation=True) for name, path in paths.items()
    }
    return {
        **{name: condition_summary(rows) for name, rows in runs.items()},
        "contrast": contrast(runs["rubric"], runs["direct"]),
        "direct_vs_length": compare_length(runs["direct"], pairs),
        "calls": sum(len(rows) for rows in runs.values()),
        "pairs": len(pairs),
        "files": {p.name: sha256_file(p) for p in paths.values()},
    }


def explain(rows, name, pairs):
    x = rows[0]
    first50 = {p.pair_id for p in pairs[:50]}
    common = [r for r in rows if r["pair_id"] in first50]
    rest = [r for r in rows if r["pair_id"] not in first50]
    return {
        "id": name,
        "label": LABELS[x["alias"]],
        "alias": x["alias"],
        "model": x["model"],
        "provider": x["provider"],
        "temperature": x["temperature"],
        "strategy": x["strategy"],
        "versions": dict(Counter(r["version"] for r in rows)),
        "calls": len(rows),
        "invalid": sum(r["choice_aligned"] is None for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "vs_length": compare_length(rows, pairs),
        "common": condition_summary(common),
        "full": condition_summary(rows),
        "additional_150": condition_summary(rest) if rest else None,
    }


def flat_rows(conditions):
    for c in conditions:
        for label in ["full", "common", "additional_150"]:
            stats = c[label]
            if not stats or (label == "common" and c["full"]["base"]["total"] == 50):
                continue
            b, s, r = stats["base"], stats["swap"], stats["repeat"]
            controlled = stats.get("matched_seed", {})
            yield {
                "condition": c["id"],
                "model": c["label"],
                "strategy": c["strategy"],
                "temperature": c["temperature"],
                "sample": c.get("sample", label),
                "total": b["total"],
                "valid": b["n"],
                "matches": b["matches"],
                "agreement": b["agreement"],
                "both_valid": s["n"],
                "reverse_matches": s["matches"],
                "balanced_agreement": s["balanced"],
                "flips": s["flips"],
                "flip_rate": s["flip_rate"],
                "first_on_flip": s["first_on_flip"],
                "second_on_flip": s["second_on_flip"],
                "repeats": r["n"],
                "repeat_flips": r["flips"],
                "stable": s["stable"],
                "controlled_n": controlled.get("n"),
                "controlled_flips": controlled.get("flips"),
                "controlled_flip_rate": controlled.get("flip_rate"),
                "stable_matches": s["stable_matches"],
                "coverage": s["coverage"],
                "stable_agreement": s["stable_agreement"],
                "group_4_0": stats["groups"]["4:0"]["agreement"],
                "group_3_1": stats["groups"]["3:1"]["agreement"],
            }


def write_table(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build():
    pairs = sample()
    files = sorted(DEST.glob("*.jsonl"))
    runs = {p.stem: load_run(p, pairs) for p in files}
    conditions = [explain(rows, key, pairs) for key, rows in runs.items()]
    comparisons = {}
    for c in conditions:
        name, alias = c["id"], c["alias"]
        controls = [REFERENCE]
        if c["strategy"] == "rubric":
            controls.append(f"{alias}_direct_{c['temperature']:g}")
        if c["temperature"]:
            controls.append(f"{alias}_{c['strategy']}_0")
        for against in dict.fromkeys(controls):
            if name != against and against in runs:
                comparisons[name + " - " + against] = contrast(
                    runs[name], runs[against]
                )
    length = length_baseline(pairs)
    rules = {}
    for label, subset in [
        ("common", pairs[:50]),
        ("full", pairs),
        ("additional_150", pairs[50:]),
    ]:
        rules[label] = {
            "length": {
                "n": len(subset),
                "ties_counted_as_misses": sum(
                    length[p.pair_id]["base"] == 0 for p in subset
                ),
                "matches": sum(length[p.pair_id]["base"] == p.majority for p in subset),
            }
        }
        wanted = {p.pair_id for p in subset}
        available = {
            k: by_pair(v)
            for k, v in runs.items()
            if k.endswith("_direct_0") and wanted <= {row["pair_id"] for row in v}
        }
        if REFERENCE not in available:
            continue
        for backup in [None, "vl2_direct_0", "light_direct_0", "pro_direct_0"]:
            if backup and backup not in available:
                continue
            rules[label][backup or "q4_only"] = cascade(
                subset, available[REFERENCE], available.get(backup)
            )
        for key, aliases in (("local_vote", MODELS), ("all_vote", MODELS | GIGA)):
            keys = [f"{alias}_direct_0" for alias in aliases]
            if all(k in available for k in keys):
                rules[label][key] = committee(subset, [available[k] for k in keys])
    legacy = ROOT / "data/generated/local_judge_cpu_base.jsonl"
    previous = by_pair(
        [json.loads(r) for r in legacy.read_text(encoding="utf-8").splitlines()]
    )
    current = by_pair(runs[REFERENCE])
    changed = sum(row["base"] != previous[k]["base"] for k, row in current.items())
    return {
        "conditions": conditions,
        "comparisons": comparisons,
        "rules": rules,
        "confirmation": confirm_prompts() if CONFIRM.is_dir() else None,
        "pairs": len(pairs),
        "source_sha256": SOURCE_SHA,
        "legacy_changes": changed,
        "legacy_compared": len(current),
        "files": {p.name: sha256_file(p) for p in files},
    }


def main():
    result = build()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tables = list(result["conditions"])
    comparisons = dict(result["comparisons"])
    if extra := result["confirmation"]:
        for strategy in ("direct", "rubric"):
            original = next(row for row in tables if row["id"] == f"q4_{strategy}_0")
            tables.append(
                dict(
                    original,
                    full=extra[strategy],
                    common=None,
                    additional_150=None,
                    sample="confirmation",
                )
            )
        comparisons["confirmation: q4_rubric_0 - q4_direct_0"] = extra["contrast"]
    write_table("metrics.csv", list(flat_rows(tables)))
    write_table(
        "contrasts.csv",
        [{"contrast": name, **stats} for name, stats in comparisons.items()],
    )
    from trials_report import render

    (OUTPUT / "report.html").write_text(render(result), encoding="utf-8")
    calls = sum(c["calls"] for c in result["conditions"]) + (
        result["confirmation"] or {}
    ).get("calls", 0)
    print(
        len(result["conditions"]),
        "conditions,",
        calls,
        "real model calls. Output:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
