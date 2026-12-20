"""Compare the Google Slides export with the offline K06 analysis."""

import csv
import re
import xml.etree.ElementTree as ET
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zipfile import ZipFile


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


def check_sources(slides: ZipFile, i: int, notes: str) -> None:
    """Resolve visible footer links, excluding notes and unused relationships."""
    data = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval"
    raw = data + "/blob/main/alpaca_farm_human_crossannotations.json"
    shi = "https://doi.org/10.18653/v1/2025.ijcnlp-long.18"
    calderon = "https://doi.org/10.18653/v1/2025.acl-long.782"
    hanley = "https://doi.org/10.1148/radiology.143.1.7063747"
    repo = "https://github.com/alukiko/AlpacaFarm_RL/blob/main/"
    panel = repo + "experiments/routerai_temperature/"
    required = {
        2: [raw, repo + "docs/pilot_data_audit.md"],
        3: [calderon, shi, hanley],
        4: [raw, repo + "results/ultra_panel/judges.csv"],
        5: [shi, hanley],
        8: [raw],
        10: [panel + "results.md", panel + "metrics.csv"],
        11: [panel + "metrics.csv"],
        14: [repo + "README.md"],
    }
    rels = ET.fromstring(slides.read(f"ppt/slides/_rels/slide{i}.xml.rels"))
    targets = {
        r.get("Id"): r.get("Target") for r in rels if r.get("TargetMode") == "External"
    }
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
            if (
                url.startswith("https://doi.org/")
                and url.removeprefix("https://doi.org/") not in label
            ):
                raise ValueError(f"DOI caption differs from link on slide {i}")
            visible.add(url)
    if missing := set(required.get(i, [])) - visible:
        raise ValueError(f"Missing footer on slide {i}: {sorted(missing)}")
    if i == 2 and data not in notes:
        raise ValueError("Missing dataset source in the notes for slide 2")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paragraphs(xml: ET.Element) -> list[str]:
    return [
        "".join(node.text or "" for node in p.findall(".//{*}t")).strip()
        for p in xml.findall(".//{*}p")
    ]


def table_blocks(xml: ET.Element) -> tuple:
    # Each cell in the exported table contains one paragraph per model.
    blocks = []
    for row in xml.findall(".//{*}tbl/{*}tr"):
        cells = [paragraphs(cell) for cell in row.findall("{*}tc")]
        if len(cells) != 4:
            raise ValueError("Expected a four-column results table")
        blocks.append(list(zip(*cells, strict=True)))
    return tuple(blocks)


def percent(value) -> str:
    rounded = (Decimal(str(value)) * 100).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP
    )
    return str(rounded).replace(".", ",")


def auc(value) -> str:
    rounded = Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return str(rounded).replace(".", ",")


def compare_rows(i: int, xml: ET.Element, expected: dict, summary: dict) -> set:
    headings, models, references = table_blocks(xml)
    first = {7: "Модель", 8: "Модель · 4:0 → 3:1", 11: "Модель · T = 0,7 → 1,2"}
    agreement = "Согласие АБ → БА, %" if i == 7 else "Согласие, %"
    header = (first[i], agreement, "Устойчивость, %", "Поиск ошибок · ROC AUC")
    names = {row[0] for row in models}
    if (
        headings != [header]
        or len(names) != 10
        or len(models) != 10
        or len(expected) != 13
    ):
        raise ValueError(f"Check header or model count on slide {i}")
    if [r[0] for r in references] != list(summary):
        raise ValueError(f"Check reference rows on slide {i}")
    for name, *actual in models + references:
        values = summary.get(name, expected.get(name))
        if actual != values:
            raise ValueError(f"Slide {i}, {name}: {actual} instead of {values}")
    return names


def check_tables(pages: dict, results: Path, labels: dict) -> None:
    folder = results / "reliability"
    primary = {}
    for r in read_csv(folder / "main.csv"):
        name = r["model"]
        if name.startswith("gpt-"):
            _, version, family = name.split("-")
            name = f"GPT-{version} {family.title()}"
        primary.setdefault(name, {})[r["group"]] = r

    def first(row, prefix=""):
        return [
            percent(row[prefix + "ab"]) + " → " + percent(row[prefix + "ba"]),
            percent(row[prefix + "s"]),
            auc(row[prefix + "auc"]),
        ]

    def change(left, right, agreement="a", prefix=""):
        return [
            fmt(left[prefix + key]) + " → " + fmt(right[prefix + key])
            for key, fmt in ((agreement, percent), ("s", percent), ("auc", auc))
        ]

    stats = {r["group"]: r for r in read_csv(folder / "main_summary.csv")}
    total, unanimous, split = stats["all"], stats["4:0"], stats["3:1"]
    length = percent(total["length"])
    ref7 = {
        "Медиана 13 судей": first(total, "median_"),
        "Правило длины": [f"{length} → {length}", "–", "–"],
        "Человек": [percent(total["human"]), "–", "–"],
    }
    names7 = compare_rows(
        7, pages[7], {k: first(v["all"]) for k, v in primary.items()}, ref7
    )
    ref8 = {
        "Медиана 13 судей": change(unanimous, split, "ab", "median_"),
        "Человек": [
            percent(unanimous["human"]) + " → " + percent(split["human"]),
            "–",
            "–",
        ],
    }
    groups = {k: change(v["4:0"], v["3:1"], "ab") for k, v in primary.items()}
    if compare_rows(8, pages[8], groups, ref8) != names7:
        raise ValueError("Use the same judges on slides 7 and 8")

    by_model = {}
    for r in read_csv(folder / "router50.csv"):
        by_model.setdefault(labels[r["model"]], {})[r["temperature"]] = r
    summary = {}
    for r in read_csv(folder / "router50_summary.csv"):
        summary.setdefault(r["statistic"], {})[r["temperature"]] = r
    human = [percent(summary["mean"][t]["human"]) for t in ("0.7", "1.2")]
    ref11 = {
        "Медиана 13 судей": change(summary["median"]["0.7"], summary["median"]["1.2"]),
        "Среднее 13 судей": change(summary["mean"]["0.7"], summary["mean"]["1.2"]),
        "Человек": [" → ".join(human), "–", "–"],
    }
    temp = {k: change(v["0.7"], v["1.2"]) for k, v in by_model.items()}
    compare_rows(11, pages[11], temp, ref11)


def check_results(pages: dict, results: Path, rates: list) -> None:
    def require(i, *terms):
        page = " ".join(" ".join(paragraphs(pages[i])).split())
        for term in terms:
            if term not in page:
                raise ValueError(f"Missing on slide {i}: {term}")

    require(
        2,
        "Постановка задачи",
        "Цель",
        "Актуальность",
        "Используемые данные",
        "498",
        "648",
    )
    require(
        4, "Число совпадений с большинством", "Число оценок без пропусков", "× 100%"
    )
    require(5, "S = 100% × M / N", "ROC AUC = (1 + F₁ − F₀) / 2")
    require(6, "Отбор пар", "Показ ответов", "Разбор ответа", "Подсчёт метрик")
    primary = read_csv(results / "pilot_judges/primary.csv")
    ultra = next(r for r in primary if r["model"] == "GigaChat-3-Ultra")
    p_holm = f"{float(ultra['mcnemar_p_holm']):.4f}".replace(".", ",")
    require(
        7,
        "200 пар",
        percent(ultra["error_reduction"]) + " п. п.",
        "p Холма = " + p_holm,
    )

    judges = read_csv(results / "ultra_panel/judges.csv")
    for mode in ("repeat", "swap"):
        changes = sum(int(r[f"first50_{mode}_changes"]) for r in judges)
        require(9, f"{changes} из 650", percent(changes / 650) + "%")
    macro = {r["strategy"]: r for r in rates if r["model"] == "macro"}
    for tag in ("direct", "rubric"):
        for key in ("pct_07", "pct_12"):
            require(10, percent(float(macro[tag][key]) / 100) + "%")
    effect = macro["both"]
    interval = "–".join(percent(float(effect[k]) / 100) for k in ("low95", "high95"))
    require(
        11,
        "11 из 13",
        "95% ДИ " + interval,
        percent(float(effect["delta_pp"]) / 100) + " п. п.",
    )

    subset = read_csv(results / "reliability/router43_summary.csv")
    direct = next(
        r for r in subset if r["strategy"] == "direct" and r["temperature"] == "0.7"
    )
    mini = next(
        r
        for r in read_csv(results / "reliability/router43.csv")
        if r["model"] == "openai/gpt-4.1-mini"
        and r["strategy"] == "direct"
        and r["temperature"] == "0.7"
    )
    require(
        12,
        direct["n_pairs"] + " из 50",
        percent(direct["s"]) + "%",
        percent(mini["a"]) + "%",
        percent(mini["s"]) + "%",
        percent(mini["human"]) + "%",
    )
    for key in ("review_share", "error_coverage", "risk_changed", "risk_stable", "auc"):
        values = [float(r[key]) for r in subset]
        low, high = min(values), max(values)
        span = (
            f"{low:.2f}–{high:.2f}"
            if key == "auc"
            else f"{low:.0%}–{high:.0%}".replace("%", "", 1)
        )
        require(12, span.replace(".", ","))

    for r in judges:
        if r["model"] in ("GigaChat-3-Ultra", "gpt-6.3-astra"):
            n, matches = int(r["stable_n"]), int(r["stable_matches"])
            require(
                13,
                f"выбор в {n} парах",
                f"В {matches} из них",
                percent(matches / n) + "%",
                f"проверяет {200 - n} пар",
            )
    votes = read_csv(results / "committee/trace.csv")
    for col in ("majority_one_order", "stacked_one_order_oof"):
        require(
            13, percent(sum(r[col] == r["human"] for r in votes) / len(votes)) + "%"
        )
    require(
        14,
        "Итоги",
        "Ограничения",
        "Практическое применение",
        "27 из 158",
        "42 пары из 200",
    )


def check_slides(path: Path, results: Path) -> None:
    talk = (path.parent / "seminar_p6_talk.md").read_text(encoding="utf-8")
    segments = talk.split("## Слайд ")[1:]
    sections = [
        "Команда № 6",
        "1. Введение",
        *(["2. Методология и обзор подходов"] * 3),
        "3. Реализация",
        *(["4. Результаты и анализ"] * 7),
        "5. Заключение и выводы",
    ]
    pages = {}
    with ZipFile(path) as slides:
        files = [
            p for p in slides.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml", p)
        ]
        if (
            slides.testzip()
            or len(files) != len(sections)
            or len(segments) != len(sections)
        ):
            raise ValueError("Invalid P6 file or slide count")
        for i, section in enumerate(sections, 1):
            page = ET.fromstring(slides.read(f"ppt/slides/slide{i}.xml"))
            notes = ET.fromstring(slides.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            lines = paragraphs(notes)
            text = " ".join(lines)
            if page.get("show") == "0" or section not in " ".join(paragraphs(page)):
                raise ValueError(f"Hidden slide or missing section on slide {i}")
            if "К выступлению" not in text or "Источники" not in text:
                raise ValueError(f"Missing speaker notes on slide {i}")
            heading, body = segments[i - 1].strip().split("\n\n", 1)
            timing = lines[0].removeprefix("К выступлению · ")
            if (
                not heading.startswith(f"{i}. ")
                or not heading.endswith(timing)
                or body != lines[1]
            ):
                raise ValueError(f"Speaker notes and talk script differ on slide {i}")
            check_sources(slides, i, text)
            pages[i] = page
    if roster(" ".join(paragraphs(pages[1]))) != roster(
        " ".join(paragraphs(pages[14]))
    ):
        raise ValueError("Names and IDs on the cover and final slide must match")
    metrics = read_csv(path.parents[1] / "experiments/routerai_temperature/metrics.csv")
    rates = [r for r in metrics if r["metric"] == "order_change"]
    check_tables(pages, results, {r["model"]: r["label"] for r in rates})
    check_results(pages, results, rates)
