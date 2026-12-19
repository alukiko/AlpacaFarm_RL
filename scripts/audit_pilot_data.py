"""Recheck the pilot against local source files. Only aggregate values leave memory."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpacafarm_rl.analysis import length_choice, wilson_interval, word_count  # noqa: E402
from alpacafarm_rl.data import (  # noqa: E402
    HumanPair,
    group_human_annotations,
    load_json_rows,
    sha256_file,
)

HUMAN = ROOT / "data/raw/alpaca_farm_human_crossannotations.json"
JUDGE = ROOT / "data/raw/alpaca_eval_annotations_alpaca_eval_gpt4.json"
TEXT_FIELDS = ("instruction", "output_1", "output_2")
GROUPS = ("4:0", "3:1", "2:2")
SEED = 20261120
DRAWS = 5000


def key(texts):
    instruction, first, second = texts
    return instruction, *sorted((first, second))


def normalized(texts):
    return tuple(" ".join(t.split()) for t in texts)


def texts_of(pair):
    return pair.instruction, pair.output_1, pair.output_2


def preference(value):
    """JSON 0 is an explicit tie. Never coerce true to 1 or a missing value to 0."""
    return int(value) if type(value) in (float, int) and value in (0, 1, 2) else None


def inspect_rows(rows):
    by_key = Counter()
    seen = set()
    issues = Counter()
    for row in rows:
        seen.add(json.dumps(row, sort_keys=True, ensure_ascii=False))
        texts = tuple(row.get(k) for k in TEXT_FIELDS)
        for k, t in zip(TEXT_FIELDS, texts):
            if not isinstance(t, str) or not t.strip():
                issues[k] += 1
        if preference(row.get("preference")) is None:
            issues["preference"] += 1
        if all(isinstance(t, str) and t.strip() for t in texts):
            by_key[key(texts)] += 1
    return {
        "rows": len(rows),
        "duplicate_full_rows": len(rows) - len(seen),
        "missing_or_invalid": {k: issues[k] for k in (*TEXT_FIELDS, "preference")},
        "complete_text_keys": len(by_key),
        "repeated_text_keys": sum(n > 1 for n in by_key.values()),
        "identical_answer_rows": sum(n for (_, a, b), n in by_key.items() if a == b),
        "ties": sum(preference(r.get("preference")) == 0 for r in rows),
    }


def audit_humans(rows):
    info = inspect_rows(rows)
    if (
        any(info["missing_or_invalid"].values())
        or info["ties"]
        or info["identical_answer_rows"]
    ):
        raise ValueError(
            "Unexpected human text or vote. Review source before grouping."
        )
    seen = set()
    for r in rows:
        k = key(tuple(r[f] for f in TEXT_FIELDS))
        worker = r.get("annotator_index")
        if worker is None or (k, worker) in seen:
            raise ValueError("Missing or repeated annotator_index within a pair")
        seen.add((k, worker))
    pairs, counts = group_human_annotations(rows)
    if counts["invalid_rows"] or sum(p.n_votes for p in pairs) != len(rows):
        raise ValueError("Human vote accounting failed")
    same_after_normalization = [
        p for p in pairs if " ".join(p.output_1.split()) == " ".join(p.output_2.split())
    ]
    info.update(
        instructions=len({p.instruction for p in pairs}),
        pairs=len(pairs),
        repeated_annotator_within_pair=0,
        vote_counts=dict(sorted(Counter(p.n_votes for p in pairs).items())),
        whitespace_equivalent_answers=len(same_after_normalization),
        whitespace_equivalent_by_group=dict(
            Counter(p.agreement for p in same_after_normalization)
        ),
    )
    return pairs, info


def match_judge(pairs: list[HumanPair], rows):
    """Prefer exact texts. Keep missing votes in the index to detect collisions."""
    exact, loose = defaultdict(list), defaultdict(list)
    for r in rows:
        t = tuple(r.get(f) for f in TEXT_FIELDS)
        if not all(isinstance(x, str) and x.strip() for x in t):
            continue
        vote = preference(r.get("preference"))
        exact[key(t)].append((t, vote))
        norm = normalized(t)
        loose[key(norm)].append((norm, vote))

    multiplicity = Counter(key(normalized(texts_of(p))) for p in pairs)
    results = {}
    for pair in pairs:
        t = texts_of(pair)
        candidates = exact.get(key(t))
        kind = "exact"
        collision = False
        if not candidates:
            t = normalized(t)
            kind = "whitespace_only"
            candidates = loose.get(key(t))
            collision = multiplicity[key(t)] > 1 or t[1] == t[2]
        if not candidates:
            status, vote = "unmatched", None
        elif len(candidates) != 1 or collision:
            status, vote = f"{kind}_ambiguous", None
        else:
            ((source, vote),) = candidates
            if vote is None:
                status = f"{kind}_missing_vote"
            elif source == t:
                status = f"{kind}_direct"
            else:
                status = f"{kind}_swapped"
                vote = 3 - vote if vote else 0
        results[pair.pair_id] = (status, vote)
    return results


def overlap_summary(pairs, results):
    counts = Counter(results[p.pair_id][0] for p in pairs)
    return {
        "n": len(pairs),
        **{
            f"{kind}_{suffix}": counts[f"{kind}_{suffix}"]
            for kind in ("exact", "whitespace_only")
            for suffix in ("direct", "swapped", "ambiguous", "missing_vote")
        },
        "unmatched": counts["unmatched"],
        "reliable": sum(results[p.pair_id][1] is not None for p in pairs),
    }


def proportion(k, n):
    return {
        "count": k,
        "n": n,
        "rate": k / n if n else None,
        "wilson95": wilson_interval(k, n),
    }


def length_baseline(pairs):
    choices = [length_choice(p.output_1, p.output_2) for p in pairs]
    matches = sum(p.majority == c for p, c in zip(pairs, choices))
    equal = choices.count(0)
    return {
        "equal_lengths": equal,
        "error": proportion(len(pairs) - matches, len(pairs)),
        "longer_majority_unequal": proportion(matches, len(pairs) - equal),
    }


def length_analysis(pairs, draws=DRAWS):
    """Bootstrap whole instructions, retaining all pairs and votes within each."""
    lengths = [(word_count(p.output_1), word_count(p.output_2)) for p in pairs]
    features = {
        "sum": [a + b for a, b in lengths],
        "gap": [abs(a - b) for a, b in lengths],
    }
    cuts = {name: median(values) for name, values in features.items()}
    clusters = defaultdict(list)
    for i, p in enumerate(pairs):
        clusters[p.instruction].append(i)
    units = list(clusters.values())
    rng = random.Random(SEED)

    # Work with counts so that instructions with several pairs retain
    # their original weight. Keep the two empirical thresholds fixed.
    def counts(indices):
        out = []
        for name, values in features.items():
            for high in (False, True):
                groups = Counter(
                    pairs[i].agreement
                    for i in indices
                    if (values[i] > cuts[name]) == high
                )
                out.extend(groups[g] for g in GROUPS)
        longer = total = 0
        for i in indices:
            a, b = lengths[i]
            if a != b:
                longer += pairs[i].votes_1 if a > b else pairs[i].votes_2
                total += pairs[i].n_votes
        return out + [longer, total]

    def estimates(totals):
        values = {}
        for j, name in enumerate(features):
            low, high = totals[6 * j : 6 * j + 3], totals[6 * j + 3 : 6 * j + 6]
            for label, ix in (("3:1", [1]), ("2:2", [2]), ("any_disagreement", [1, 2])):
                if sum(low) and sum(high):
                    values[f"{name}_{label}"] = sum(high[k] for k in ix) / sum(
                        high
                    ) - sum(low[k] for k in ix) / sum(low)
        if totals[-1]:
            values["longer_vote_rate"] = totals[-2] / totals[-1]
        return values

    blocks = [counts(ix) for ix in units]
    totals = counts(range(len(pairs)))
    samples = defaultdict(list)
    for _ in range(draws):
        random_totals = list(map(sum, zip(*rng.choices(blocks, k=len(blocks)))))
        for label, value in estimates(random_totals).items():
            samples[label].append(value)
    metrics = {}
    for label, value in estimates(totals).items():
        bounds = quantiles(samples[label], n=40, method="inclusive")
        metrics[label] = {"estimate": value, "cluster95": [bounds[0], bounds[-1]]}
    slices = {}
    for j, name in enumerate(features):
        slices[name] = {
            "cut_words": cuts[name],
            "low": dict(zip(GROUPS, totals[6 * j : 6 * j + 3])),
            "high": dict(zip(GROUPS, totals[6 * j + 3 : 6 * j + 6])),
        }
    return {
        "instructions": len(units),
        "pairs": len(pairs),
        "draws": draws,
        "seed": SEED,
        "longer_votes": totals[-2],
        "votes_on_unequal_pairs": totals[-1],
        "slices": slices,
        "effects": metrics,
    }


def audit(draws=DRAWS):
    pairs, human = audit_humans(load_json_rows(HUMAN))
    standard = [p for p in pairs if p.n_votes == 4]
    eligible = [p for p in standard if p.majority]
    judge = load_json_rows(JUDGE)
    matches = match_judge(pairs, judge)
    instructions = {r["instruction"] for r in judge}
    published = inspect_rows(judge)
    published["ties_on_identical_answers"] = sum(
        preference(r.get("preference")) == 0 and r["output_1"] == r["output_2"]
        for r in judge
    )
    return {
        "sha256": {p.name: sha256_file(p) for p in (HUMAN, JUDGE)},
        "human": human,
        "agreement": {
            g: proportion(sum(p.agreement == g for p in standard), len(standard))
            for g in GROUPS
        },
        "published_gpt4": published,
        "overlap": {
            "all": overlap_summary(pairs, matches),
            "majority": overlap_summary(eligible, matches),
            "reliable_by_human_vote_count": dict(
                Counter(p.n_votes for p in pairs if matches[p.pair_id][1] is not None)
            ),
            "majority_with_same_instruction_only_check": sum(
                p.instruction in instructions for p in eligible
            ),
        },
        "length_baseline": {
            "majority": length_baseline(eligible),
            **{
                g: length_baseline([p for p in eligible if p.agreement == g])
                for g in GROUPS[:2]
            },
        },
        "length_analysis": length_analysis(standard, draws),
    }


if __name__ == "__main__":
    result = audit()
    destination = ROOT / "results/pilot_data/summary.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(destination.relative_to(ROOT))
