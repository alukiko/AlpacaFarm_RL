"""Score decisions from independent, blinded GPT sessions and previously logged judges."""

import csv
import json
import re
from pathlib import Path
from statistics import mean

from analyze_trials import (
    LABELS,
    by_pair,
    cascade,
    compare_length,
    condition_summary,
    contrast,
    load_run,
)
from blind_packets import BALLOTS, BATCH, JUDGES, MODES, fingerprints
from run_trials import DEST, ROOT, presented, sample
from alpacafarm_rl.analysis import length_choice
from alpacafarm_rl.data import sha256_file
from alpacafarm_rl.trial_stats import bootstrap_interval, discordance

OUT = ROOT / "results/judge_panel"


def read_choices(path: Path, count: int, *, allow_missing=False):
    """Refuse extra, missing or misordered batches, not just wrong ballot length."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if count % BATCH or len(lines) != count // BATCH:
        raise ValueError(f"{path.name}: incomplete set of batches")
    choices = []
    alphabet = "12?" if allow_missing else "12"
    for index, line in enumerate(lines, start=1):
        m = re.fullmatch(rf"{index:02d} ([{alphabet}]{{{BATCH}}})", line)
        if not m:
            raise ValueError(f"{path.name}: malformed or misplaced packet {index}")
        choices.extend(None if ch == "?" else int(ch) for ch in m[1])
    return choices


def align(pair, mode, choice):
    _, swapped = presented(pair, mode, "direct")
    return {
        "pair_id": pair.pair_id,
        "mode": mode,
        "human_majority": pair.majority,
        "group": pair.agreement,
        "presented_swapped": swapped,
        "choice_presented": choice,
        "choice_aligned": 3 - choice if swapped and choice is not None else choice,
    }


def load_ballots(alias, pairs, *, judges=JUDGES, allow_missing=False):
    rows = []
    for session, (mode, variant) in enumerate(MODES.items(), 1):
        path = BALLOTS / f"{alias}_{session}.txt"
        choices = read_choices(path, len(pairs), allow_missing=allow_missing)
        for index, (pair, choice) in enumerate(zip(pairs, choices, strict=True), 1):
            rows.append(
                {
                    "model": judges[alias],
                    "provider": "codex",
                    "packet": variant + f"{(index - 1) // BATCH + 1:02d}",
                    "id": index,
                    **align(pair, mode, choice),
                }
            )
    return rows


def swap_vs_repeat(rows):
    """Paired excess disagreement. Both outcomes use the same reference call."""
    delta = []
    for d in by_pair(rows).values():
        if any(d.get(k) is None for k in MODES):
            continue
        delta.append(int(d["base"] != d["swap"]) - int(d["base"] != d["repeat"]))
    swap_only, repeat_only, p = discordance(delta)
    return {
        "n": len(delta),
        "swap_only": swap_only,
        "repeat_only": repeat_only,
        "delta": mean(delta),
        "paired_95": bootstrap_interval(delta),
        "p": p,
    }


def describe(rows, pairs):
    unequal = [p for p in pairs if length_choice(p.output_1, p.output_2)]
    return {
        "stats": condition_summary(rows),
        "swap_vs_repeat": swap_vs_repeat(rows),
        "length": compare_length(rows, pairs),
        "length_without_ties": compare_length(rows, unequal),
    }


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build():
    pairs = sample()
    raw = {alias: load_ballots(alias, pairs) for alias in JUDGES}
    names = {**JUDGES, **{alias: LABELS[alias] for alias in ("q4", "light", "vl4")}}
    paths = [BALLOTS / f"{a}_{k}.txt" for a in JUDGES for k in (1, 2, 3)]
    for alias in sorted(names.keys() - JUDGES.keys()):
        path = DEST / f"{alias}_direct_0.jsonl"
        raw[alias] = load_run(path, pairs)
        paths.append(path)
    conditions = {}
    for alias in names:
        rows = raw[alias]
        indices = {p.pair_id for p in pairs[:50]}
        conditions[alias] = {
            "model": names[alias],
            "provider": rows[0]["provider"],
            "full": describe(rows, pairs),
            "first50": describe(
                [r for r in rows if r["pair_id"] in indices], pairs[:50]
            ),
        }
    comparisons = {}
    for alias, control in [
        ("sol", "luna"),
        ("sol", "q4"),
        ("luna", "q4"),
        ("sol", "light"),
        ("luna", "light"),
    ]:
        comparisons[f"{alias}-{control}"] = contrast(raw[alias], raw[control])
    example = next(p for p in pairs if p.pair_id.startswith("6a44b04bcb16"))
    data = {
        "design": {
            "pairs": len(pairs),
            "packet_size": BATCH,
            "gpt_sessions": len(JUDGES) * len(MODES),
            "reasoning_effort": "medium",
            "gpt_temperature": None,
            "gpt_seed": None,
            "gpt_decisions": sum(len(raw[a]) for a in JUDGES),
            "order": list(MODES.items()),
        },
        "models": conditions,
        "contrasts": comparisons,
        "backup_for_q4": {
            alias: cascade(pairs, by_pair(raw["q4"]), by_pair(raw[alias]))
            for alias in ("sol", "luna", "light")
        },
        "example_189": {k: by_pair(raw[k])[example.pair_id] for k in names},
        "packet_sha256": {v: fingerprints(pairs, v) for v in ("A", "B")},
        "files": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in sorted(paths)
        },
    }
    write_csv("gpt_decisions.csv", [r for a in JUDGES for r in raw[a]])
    flat = []
    for c in conditions.values():
        for group in ["full", "first50"]:
            result = c[group]
            stats = result["stats"]
            b, s, r = stats["base"], stats["swap"], stats["repeat"]
            flat.append(
                {
                    "model": c["model"],
                    "provider": c["provider"],
                    "sample": group,
                    "n": b["n"],
                    "base_matches": b["matches"],
                    "base_rate": b["agreement"],
                    "reversed_matches": s["matches"],
                    "paired_n": s["n"],
                    "balanced_rate": s["balanced"],
                    "swaps_changed": s["flips"],
                    "swaps_rate": s["flip_rate"],
                    "repeats_changed": r["flips"],
                    "repeat_n": r["n"],
                    "repeat_rate": r["flip_rate"],
                    "both_first": s["first_on_flip"],
                    "both_second": s["second_on_flip"],
                    "stable_n": s["stable"],
                    "stable_matches": s["stable_matches"],
                    "stable_agreement": s["stable_agreement"],
                    "stable_coverage": s["coverage"],
                    "swap_vs_repeat_n": result["swap_vs_repeat"]["n"],
                    "swap_vs_repeat_p": result["swap_vs_repeat"]["p"],
                }
            )
    write_csv("judges.csv", flat)
    (OUT / "gpt.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return data


if __name__ == "__main__":
    result = build()
    print(result["design"])
    for name, c in result["models"].items():
        s = c["full"]["stats"]
        print(name, s["base"]["matches"], s["swap"]["flips"], s["repeat"]["flips"])
