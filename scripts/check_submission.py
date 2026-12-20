"""Rebuild saved K06 results offline in a temporary directory, then run tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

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
    with (work / "results/ultra_panel/judges.csv").open(encoding="utf-8-sig") as f:
        judges = list(csv.DictReader(f))
    if len(judges) != 13 or len({r["model"] for r in judges}) != 13:
        raise ValueError("Expected 13 distinct judges in the main comparison")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    criteria = (ROOT / "docs/pilot_judges.md").read_text(encoding="utf-8")
    comparison = (ROOT / "docs/judge_comparison.md").read_text(encoding="utf-8")
    for row in judges:
        model = row["model"]
        if model.startswith("gpt-"):
            _, version, family = model.split("-")
            model = f"GPT-{version} {family.title()}"
        n = int(row["base_eligible"])
        errors = n - int(row["base_matches"])
        prefix = f"| {model} | {errors}/{n}"
        if prefix + " |" not in readme or prefix + " (" not in criteria:
            raise ValueError(f"Check first-presentation errors for {model}")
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


def roster(page: str) -> set[tuple[str, str]]:
    """Keep the association between each full name and its student ID."""
    names = re.findall(
        r"\b([А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+)"
        r"[\s·|,(:—–-]*(?:ИСУ[\s№:]*)?(\d{6})\b",
        page,
    )
    if (
        "ИСУ" not in page
        or len(names) != 3
        or len({name for name, _ in names}) != 3
        or len({number for _, number in names}) != 3
    ):
        raise ValueError("Expected three full names with distinct student IDs")
    return set(names)


def check_temperature_slides(prompts: str, table: list[list[str]]) -> None:
    """Compare slides 9 and 10 with the separate 13-model RouterAI series."""
    with (TEMPERATURE / "metrics.csv").open(newline="", encoding="utf-8-sig") as f:
        rates = {
            (row["strategy"], row["model"]): row
            for row in csv.DictReader(f)
            if row["metric"] == "order_change"
        }

    def percent(row: dict, key: str) -> str:
        return f"{float(row[key]):.1f}%".replace(".", ",")

    for strategy in ("direct", "rubric"):
        row = rates[strategy, "macro"]
        if any(percent(row, key) not in prompts for key in ("pct_07", "pct_12")):
            raise ValueError(f"Check {strategy} instruction rates on slide 9")

    if table[0] != ["Модель", "T = 0,7 → 1,2", "Δ, п. п."] * 2:
        raise ValueError("Check temperature table header on slide 10")
    expected = {}
    for (strategy, model), row in rates.items():
        if strategy != "both":
            continue
        label = "Среднее" if model == "macro" else row["label"]
        shift = f"{percent(row, 'pct_07')} → {percent(row, 'pct_12')}"
        # Round the original difference only after subtracting the rates.
        delta = f"{float(row['delta_pp']):+.1f}".replace(".", ",").replace("-", "−")
        expected[label] = [shift, delta]
    actual = {row[j]: row[j + 1:j + 3] for row in table[1:] for j in (0, 3)}
    if len(expected) != 14 or actual != expected:
        raise ValueError("Check the 13 models and mean on slide 10")


def check_sources(slides: ZipFile, i: int, notes: str) -> None:
    """Resolve visible footer links, excluding notes and unused relationships."""
    data = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval"
    raw = data + "/blob/main/alpaca_farm_human_crossannotations.json"
    shi = "https://doi.org/10.18653/v1/2025.ijcnlp-long.18"
    wolpert = "https://doi.org/10.1016/S0893-6080(05)80023-1"
    repo = "https://github.com/alukiko/AlpacaFarm_RL/blob/main/"
    panel = repo + "experiments/routerai_temperature/"
    required = {
        2: [raw, repo + "docs/pilot_data_audit.md"],
        3: [raw, repo + "docs/judge_trials.md"],
        4: [raw, shi],
        5: [raw, shi],
        6: [repo + "results/ultra_panel/judges.csv"],
        7: [raw, repo + "docs/judge_comparison.md"],
        8: [shi, repo + "docs/judge_comparison.md"],
        9: [panel + "results.md", panel + "metrics.csv"],
        10: [shi, panel + "metrics.csv"],
        11: [wolpert, shi, repo + "results/committee/trace.csv"],
        12: [repo + "README.md"],
    }
    rels = ET.fromstring(slides.read(f"ppt/slides/_rels/slide{i}.xml.rels"))
    targets = {r.get("Id"): r.get("Target") for r in rels if r.get("TargetMode") == "External"}
    xml = ET.fromstring(slides.read(f"ppt/slides/slide{i}.xml"))
    visible = set()
    rel_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    for shape in xml.findall(".//{*}sp"):
        offset = shape.find(".//{*}off")
        # Source captions on the 405 pt canvas begin in the bottom fifth.
        if offset is None or not 324 <= int(offset.get("y")) / 12700 < 405:
            continue
        label = "".join(t.text or "" for t in shape.findall(".//{*}t"))
        for click in shape.findall(".//{*}hlinkClick"):
            url = targets.get(click.get(rel_id))
            if not url or not label.strip():
                continue
            if url.startswith("https://doi.org/") and url.removeprefix("https://doi.org/") not in label:
                raise ValueError(f"DOI caption differs from link on slide {i}")
            visible.add(url)
    if missing := set(required[i]) - visible:
        raise ValueError(f"Missing footer on slide {i}: {sorted(missing)}")
    if i == 2 and data not in notes:
        raise ValueError("Missing dataset source in the notes for slide 2")


def check_slides(path: Path) -> None:
    """Verify that the exported defense still has its notes, sources and roster."""
    with ZipFile(path) as slides:

        def text_of(part: str) -> str:
            xml = ET.fromstring(slides.read(part))
            paragraphs = [
                "".join(node.text or "" for node in p.findall(".//{*}t"))
                for p in xml.findall(".//{*}p")
            ]
            return " ".join(" ".join(paragraphs).split())

        pages = [
            name
            for name in slides.namelist()
            if re.fullmatch(r"ppt/slides/slide\d+.xml", name)
        ]
        if slides.testzip() or len(pages) != 12:
            raise ValueError("Invalid P6 file or slide count")
        cover = text_of("ppt/slides/slide1.xml")
        members = roster(cover)
        if "Команда № 6" not in cover:
            raise ValueError("Check team number on the cover")
        sections = [
            "1. Введение", "1. Введение", "2. Методология и обзор подходов",
            "3. Реализация", *["4. Результаты и анализ"] * 6,
            "5. Заключение и выводы",
        ]
        for i in range(1, len(pages) + 1):
            page = text_of(f"ppt/slides/slide{i}.xml")
            notes = text_of(f"ppt/notesSlides/notesSlide{i}.xml")
            if (
                not page.strip()
                or "К выступлению" not in notes
                or "Источники" not in notes
            ):
                raise ValueError(f"Missing content or speaker notes on slide {i}")
            if i == 1:
                continue
            if sections[i - 2] not in page:
                raise ValueError(f"Missing section marker on slide {i}")
            check_sources(slides, i, notes)
            if i == 2 and not re.search(
                r"Постановка задачи.*Цель.*Актуальность.*Используемые данные", page
            ):
                raise ValueError("Expected the ordered introduction after the cover")
            if i == 3 and "Какие эксперименты мы провели" not in page:
                raise ValueError("Expected the experiment overview after the introduction")
            if i == 4 and not all(term in page for term in (
                "Shi et al. (2025)", "MTBench", "DevBench", "Наш эксперимент",
                "AlpacaFarm", "большинством людей", "Число совпадений с большинством",
                "Число оценок без пропусков", "× 100%",
            )):
                raise ValueError("Expected a concrete literature comparison on slide 4")
            if i == 5 and not all(term in page for term in (
                "Отбор пар", "Показ ответов", "Разбор ответа", "Подсчёт метрик",
            )):
                raise ValueError("Missing experimental stages on slide 5")
            if i == 6 and "Правило длины" not in page:
                raise ValueError("Expected the length baseline alongside the judges")
            if i == 8 and not all(term in page for term in ("4,5%", "30,6%")):
                raise ValueError("Check repeat and swap rates on slide 8")
            if i in (6, 7, 10):
                xml = ET.fromstring(slides.read(f"ppt/slides/slide{i}.xml"))
                rows = [
                    ["".join(node.text or "" for node in cell.findall(".//{*}t"))
                     for cell in row.findall("{*}tc")]
                    for row in xml.findall(".//{*}tbl/{*}tr")
                ]
                if len(rows) != 8 or any(len(row) != 6 for row in rows):
                    raise ValueError(f"Missing comparison table on slide {i}")
                if i == 10:
                    check_temperature_slides(text_of("ppt/slides/slide9.xml"), rows)
            if i == 11 and not all(
                term in page for term in ("Astra", "Ultra", "68,1%", "82,9%", "188", "158")
            ):
                raise ValueError("Check review coverage and agreement on slide 11")
        if not all(term in page for term in ("Итоги", "Ограничения", "Практическое применение")):
            raise ValueError("Expected findings, limitations and practical use on the final slide")
        if roster(page) != members:
            raise ValueError("Full names and IDs on the cover and final slide must match")


def main() -> None:
    check_slides(ROOT / "docs" / "K06_P6.pptx")
    python = [sys.executable, "-B", "-E", "-s", "-X", "utf8"]
    subprocess.run([*python, TEMPERATURE / "test_panel.py"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="k06-") as directory:
        work = Path(directory)
        stage_inputs(work)
        run_all(work)
        check_pilot(work)
        check_report_tables(work)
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
