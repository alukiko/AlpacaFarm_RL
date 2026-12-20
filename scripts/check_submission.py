"""Rebuild saved K06 results offline in a temporary directory, then run tests."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from check_slides import auc, check_slides, percent, read_csv
from run_analysis import run_all

ROOT = Path(__file__).resolve().parents[1]
TEMPERATURE = ROOT / "experiments" / "routerai_temperature"
EXPECTED_ROWS = {
    "pair_metrics.csv": 648,
    "judge_overlap_audit.csv": 648,
    "padding_probe.csv": 100,
    "local_judge_pair_metrics.csv": 200,
    "order_swap_probe.csv": 50,
    "same_order_repeat_probe.csv": 50,
}


def canonical_bytes(path: Path) -> bytes:
    # Git checkouts and Path.write_text may use different line endings on Windows.
    return path.read_bytes().replace(b"\r\n", b"\n")


def stage_inputs(work: Path) -> None:
    for name in ("journal.jsonl.gz", "routes.json"):
        source = TEMPERATURE / name
        target = work / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    for folder in ("src", "scripts", "tests", "data"):
        extensions = {".json", ".jsonl", ".txt"} if folder == "data" else {".py"}
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in extensions or not path.is_file():
                continue
            target = work / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(canonical_bytes(path))


def check_pilot(work: Path) -> None:
    results = work / "results" / "pilot_controls"
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    for source in summary["source_data"].values():
        path = work / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source checksum mismatch: {source['path']}")

    tables = {}
    for name, count in EXPECTED_ROWS.items():
        with (results / name).open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != count or len({row["pair_id"] for row in rows}) != count:
            raise ValueError(f"Expected {count} unique pair IDs in {name}")
        tables[name] = rows

    eligible = [r for r in tables["pair_metrics.csv"] if r["eligible"] == "True"]
    if len(eligible) != 498 or summary["primary_eligible_pairs"] != len(eligible):
        raise ValueError("Unexpected number of pairs with a four-vote majority")
    if (
        sum(int(r["length_error"]) for r in eligible)
        != summary["main_evaluator"]["errors"]
    ):
        raise ValueError("Word-length baseline differs from the pilot summary")

    matched = {
        r["pair_id"]
        for r in tables["judge_overlap_audit.csv"]
        if r["orientation"] in ("direct", "swapped")
    }
    if sum(r["pair_id"] in matched for r in eligible) >= 200:
        raise ValueError("Published judge now meets the pilot sample threshold")
    judge = summary["local_judge"]
    if judge["valid_decisions"] != 200 or judge["options"]["num_gpu"] != 0:
        raise ValueError("Expected 200 valid decisions in the CPU pilot")
    if judge["order_swap"]["n"] != 50 or judge["same_order_repeat"]["n"] != 50:
        raise ValueError("Expected 50 pairs for both CPU pilot controls")


def check_report_tables(work: Path) -> None:
    """Catch missing judges and stale numbers in the published Markdown tables."""
    judges = read_csv(work / "results/ultra_panel/judges.csv")
    if len(judges) != 13 or len({r["model"] for r in judges}) != 13:
        raise ValueError("Expected 13 distinct judges in the main comparison")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    criteria = (ROOT / "docs/pilot_judges.md").read_text(encoding="utf-8")
    comparison = (ROOT / "docs/judge_comparison.md").read_text(encoding="utf-8")
    folder = work / "results/reliability"
    scores = {
        r["model"]: r for r in read_csv(folder / "main.csv") if r["group"] == "all"
    }
    for row in judges:
        model = row["model"]
        score = scores[model]
        if model.startswith("gpt-"):
            _, version, family = model.split("-")
            model = f"GPT-{version} {family.title()}"
        n = int(row["base_eligible"])
        errors = n - int(row["base_matches"])
        prefix = f"| {model} | {errors}/{n}"
        if prefix + " |" not in readme or prefix + " (" not in criteria:
            raise ValueError(f"Check first-presentation errors for {model}")
        metrics = (
            f"| {model} | {percent(score['ab'])}% → {percent(score['ba'])}% | "
            f"{percent(score['s'])}% | {auc(score['auc'])} |"
        )
        if metrics not in readme:
            raise ValueError(f"Check README reliability metrics for {model}")
        full = (
            f"| {model} | {row['base_matches']}/{n} | "
            f"{row['swap_matches']}/{row['swap_valid']} | "
            f"{row['repeat_matches']}/{row['repeat_valid']} | "
            f"{row['repeat_changes']}/{row['repeat_n']} | "
            f"{row['swap_changes']}/{row['both_orders_n']} | "
            f"{row['first_twice']} + {row['second_twice']} | "
            f"{row['stable_matches']}/{row['stable_n']} |"
        )
        common = (
            f"| {model} | {row['unanimous_matches']}/{row['unanimous_n']} | "
            f"{row['majority_3_1_matches']}/{row['majority_3_1_n']} | "
            f"{row['first50_repeat_changes']}/50 | {row['first50_swap_changes']}/50 |"
        )
        if full not in comparison or common not in comparison:
            raise ValueError(f"Check both comparison tables for {model}")

    fields = ("risk_changed", "risk_stable", "review_share", "error_coverage")
    for row in read_csv(folder / "router43_summary.csv"):
        prompt = {"direct": "Краткая", "rubric": "Пошаговая"}[row["strategy"]]
        rates = [f"{float(row[key]):.2%}" for key in fields]
        values = [prompt, row["temperature"], *rates, auc(row["auc"])]
        if "| " + " | ".join(values).replace(".", ",") + " |" not in readme:
            raise ValueError(
                f"Check README review rates for {prompt}, T={row['temperature']}"
            )


def comparable_result(path: Path) -> bytes:
    data = canonical_bytes(path)
    if path.name != "seeds.json":
        return data

    # Python 3.12 changed float summation. Only the bootstrap endpoints on
    # fractional seed scores differ in the last few digits across versions.
    def round_limits(record: dict) -> dict:
        if "paired_95" in record:
            # Tiny negative endpoints can round to -0.0 instead of 0.0.
            record["paired_95"] = [round(x, 14) or 0.0 for x in record["paired_95"]]
        return record

    return json.dumps(json.loads(data, object_hook=round_limits)).encode("utf-8")


def compare_results(work: Path) -> int:
    def files(root: Path) -> set[Path]:
        return {
            p.relative_to(root)
            for p in (root / "results").rglob("*")
            if p.is_file() and p.suffix in {".csv", ".json", ".html"}
        }

    saved = files(ROOT)
    rebuilt = files(work)
    if saved != rebuilt:
        changes = sorted(str(path) for path in saved ^ rebuilt)
        raise ValueError("Saved and rebuilt file lists differ: " + ", ".join(changes))
    changed = [
        str(path)
        for path in sorted(saved)
        if comparable_result(ROOT / path) != comparable_result(work / path)
    ]
    if changed:
        raise ValueError("Saved results differ from the rebuild: " + ", ".join(changed))
    return len(saved)


def main() -> None:
    python = [sys.executable, "-B", "-E", "-s", "-X", "utf8"]
    subprocess.run([*python, TEMPERATURE / "test_panel.py"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="k06-") as directory:
        work = Path(directory)
        stage_inputs(work)
        run_all(work)
        check_pilot(work)
        check_report_tables(work)
        check_slides(ROOT / "docs" / "K06_P6.pptx", work / "results")
        count = compare_results(work)
        subprocess.run(
            [*python, "-m", "unittest", "discover", "-s", "tests"], cwd=work, check=True
        )
    print(
        f"K06 submission check: PASS. {count} files match "
        "(normalized line endings and seed intervals rounded to 14 decimals)."
    )


if __name__ == "__main__":
    main()
