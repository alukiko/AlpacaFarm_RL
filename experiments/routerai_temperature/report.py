"""Reproduce the temperature comparison from the saved RouterAI responses, offline."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import run_trials as rt  # noqa: E402

TEMPS = (0.7, 1.2)
PROMPTS = ("direct", "rubric")
MODES = ("base", "swap")
SEEDS = (11, 23, 42, 43, 101)
ROUTES = json.loads((HERE / "routes.json").read_text(encoding="utf-8"))
NAMES = {
    "sber/gigachat-4": "GigaChat 4",
    "sber/gigachat-3.5-ultra": "GigaChat 3.5 Ultra",
    "openai/gpt-4o-mini": "GPT-4o mini",
    "openai/gpt-4.1-mini": "GPT-4.1 mini",
    "qwen/qwen3-30b-a3b-instruct-2507": "Qwen3 30B A3B",
    "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL 30B A3B",
    "meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B",
    "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B",
    "google/gemma-3-4b-it": "Gemma 3 4B",
    "google/gemma-3-12b-it": "Gemma 3 12B",
    "mistralai/mistral-nemo": "Mistral Nemo",
    "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2",
    "microsoft/phi-4": "Phi-4",
}
MEASURES = (
    "agreement",
    "order_change",
    "seed_change",
    "first",
    "longer",
    "agreement_4_0",
    "agreement_3_1",
)
B = 10000
RNG_SEED = 60623
PAIRS = {p.pair_id: p for p in rt.sample()[:50]}
GROUPS = {
    q: i for i, q in enumerate(sorted(set(p.instruction for p in PAIRS.values())))
}
assert set(ROUTES) == set(NAMES) and len(PAIRS) == 50 and len(GROUPS) == 49


def longer(p):
    x, y = len(p.output_1.split()), len(p.output_2.split())
    return 1 if x > y else 2 if y > x else 0


def load(path):
    records = defaultdict(dict)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m, pair, seed = r["model"], r["pair_id"], r["seed"]
            p = PAIRS[pair]
            t, strategy, mode = r["temperature"], r["strategy"], r["mode"]
            index = pair, seed, t, strategy, mode
            prompt, swap = rt.presented(p, mode, strategy)
            choice = r["choice_presented"]
            assert seed in SEEDS and t in TEMPS and index not in records[m]
            assert mode in MODES and strategy in PROMPTS and ROUTES[m] == r["route"]
            assert r["status"] == 200 and r["cost"] >= 0 and math.isfinite(r["cost"])
            assert r["human_majority"] == p.majority and r["agreement"] == p.agreement
            assert sha256(prompt.encode()).hexdigest() == r["prompt_sha256"]
            assert r["presented_swapped"] == swap and choice in (None, 1, 2)
            assert r["choice_aligned"] == (3 - choice if swap and choice else choice)
            records[m][index] = r
    return records


def collect(records, prompts):
    # Axes: independent request, metric, denominator / numerator 0.7 / numerator 1.2.
    x = np.zeros((len(GROUPS), len(MEASURES), 3), dtype=np.int64)
    for pair, p in PAIRS.items():
        seeds = [
            s
            for s in SEEDS
            if all(
                records.get((pair, s, t, tag, mode), {}).get("choice_aligned")
                for t, tag, mode in product(TEMPS, PROMPTS, MODES)
            )
        ]
        a = x[GROUPS[p.instruction]]
        for j, t in enumerate(TEMPS, 1):
            for tag in prompts:
                for s in seeds:
                    raw = [records[pair, s, t, tag, mode] for mode in MODES]
                    left, right = (q["choice_aligned"] for q in raw)
                    agree = (left == p.majority) + (right == p.majority)
                    a[0, j] += agree
                    a[1, j] += left != right
                    a[3, j] += sum(q["choice_presented"] == 1 for q in raw)
                    a[4, j] += 2 * (longer(p) == p.majority)
                    a[5 if p.agreement == "4:0" else 6, j] += agree
                for s1, s2 in combinations(seeds, 2):
                    for mode in MODES:
                        a[2, j] += (
                            records[pair, s1, t, tag, mode]["choice_aligned"]
                            != records[pair, s2, t, tag, mode]["choice_aligned"]
                        )
        n = len(seeds) * len(prompts)
        a[:, 0] += [
            2 * n,
            n,
            2 * math.comb(len(seeds), 2) * len(prompts),
            2 * n,
            2 * n,
            2 * n * (p.agreement == "4:0"),
            2 * n * (p.agreement == "3:1"),
        ]
    return x


def instruction_effect(counts, weights):
    """Compare prompts on the same pair/seed blocks, averaging both temperatures."""
    brief, steps = counts["direct"], counts["rubric"]
    if not np.array_equal(brief[:, :, 0], steps[:, :, 0]):
        raise ValueError("Both prompts must use the same observations")
    # Each block contributes one swap comparison at each temperature.
    n = 2 * brief[:, :, 0]
    flips = [a[:, :, 1:].sum(axis=2) for a in (brief, steps)]
    diff = flips[1] - flips[0]
    model_diff = diff.sum(axis=0)
    sample_n = weights @ n
    boot = (100 * (weights @ diff) / np.where(sample_n, sample_n, np.nan)).mean(axis=1)
    low, high = np.nanquantile(boot, [0.025, 0.975])
    return {
        "decreased": int((model_diff < 0).sum()),
        "increased": int((model_diff > 0).sum()),
        "tied": int((model_diff == 0).sum()),
        "rates": [(100 * a.sum(axis=0) / n.sum(axis=0)).mean() for a in flips],
        "delta": (100 * model_diff / n.sum(axis=0)).mean(),
        "low": low,
        "high": high,
    }


def summarize(panel, out):
    # Every bootstrap draw is shared across temperatures, models and instructions.
    k = len(GROUPS)
    weights = np.random.default_rng(RNG_SEED).multinomial(k, [1 / k] * k, size=B)
    models = list(NAMES)
    prompt_counts = {}
    for name, tags in (
        ("both", PROMPTS),
        ("direct", ("direct",)),
        ("rubric", ("rubric",)),
    ):
        x = np.stack([collect(panel[m], tags) for m in models], axis=1)
        if name in PROMPTS:
            prompt_counts[name] = x[:, :, MEASURES.index("order_change"), :]
        totals = x.sum(axis=0)
        if not (totals[:, :, 0] > 0).all():
            raise ValueError("Missing complete comparisons")
        rates = totals[:, :, 1:] * 100.0 / totals[:, :, :1]
        rates = np.concatenate((rates, rates.mean(axis=0, keepdims=True)))
        contrasts = x[:, :, :, 2] - x[:, :, :, 1]
        denom = weights @ x[:, :, :, 0].reshape(k, -1)
        numer = weights @ contrasts.reshape(k, -1)
        boot = (100.0 * numer / np.where(denom > 0, denom, np.nan)).reshape(
            B, len(models), -1
        )
        boot = np.concatenate((boot, boot.mean(axis=1, keepdims=True)), axis=1)
        lower, upper = np.nanquantile(boot, [0.025, 0.975], axis=0)
        for i, m in enumerate(models + ["macro"]):
            macro = m == "macro"
            for j, metric in enumerate(MEASURES):
                a, b = rates[i, j]
                n, count_a, count_b = totals[i, j] if not macro else ("", "", "")
                out.append(
                    dict(
                        model=m,
                        label=NAMES.get(m, "Среднее по моделям"),
                        strategy=name,
                        metric=metric,
                        n_per_temp=n,
                        count_07=count_a,
                        count_12=count_b,
                        pct_07=round(float(a), 6),
                        pct_12=round(float(b), 6),
                        delta_pp=round(float(b - a), 6),
                        low95=round(float(lower[i, j]), 6),
                        high95=round(float(upper[i, j]), 6),
                    )
                )
    return instruction_effect(prompt_counts, weights)


def coverage(panel):
    result = []
    for m in NAMES:
        rec = list(panel[m].values())
        for t in TEMPS:
            block = [r for r in rec if r["temperature"] == t]
            valid = [r for r in block if r["choice_aligned"]]
            result.append(
                dict(
                    model=m,
                    temperature=t,
                    provider="|".join(sorted({r["provider"] for r in block})),
                    version="|".join(sorted({r["version"] for r in block})),
                    responses=len(block),
                    valid=len(valid),
                    invalid=len(block) - len(valid),
                    invalid_length=sum(
                        r["finish"] == "length" and not r["choice_aligned"]
                        for r in block
                    ),
                    fenced=sum(r["fenced"] for r in block),
                    input_tokens=sum(r["input_tokens"] or 0 for r in block),
                    output_tokens=sum(r["output_tokens"] or 0 for r in block),
                    cost_rub=math.fsum(r["cost"] for r in block),
                    all_valid_agreement_pct=100
                    * sum(r["choice_aligned"] == r["human_majority"] for r in valid)
                    / len(valid),
                )
            )
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def transitions(panel):
    rows = []
    for m, rec in sorted(panel.items()):
        for tag in PROMPTS:
            for t in ("temperature", "instruction"):
                index = Counter()
                for pid, p in PAIRS.items():
                    for s in SEEDS:
                        if not all(
                            rec.get((pid, s, u, a, b), {}).get("choice_aligned")
                            for u, a, b in product(TEMPS, PROMPTS, MODES)
                        ):
                            continue
                        for mode in MODES:
                            conditions = (
                                [(u, tag) for u in TEMPS]
                                if t == "temperature"
                                else [(TEMPS[PROMPTS.index(tag)], v) for v in PROMPTS]
                            )
                            a, b = [
                                rec[pid, s, u, v, mode]["choice_aligned"] == p.majority
                                for u, v in conditions
                            ]
                            index[a, b] += 1
                n = sum(index.values())
                key = tag if t == "temperature" else str(TEMPS[PROMPTS.index(tag)])
                rows.append(
                    dict(
                        model=m,
                        change=t,
                        fixed=key,
                        n=n,
                        both_match=index[True, True],
                        neither_match=index[False, False],
                        gained=index[False, True],
                        lost=index[True, False],
                        switched_pct=100
                        * (index[False, True] + index[True, False])
                        / n,
                        agreement_delta_pp=100
                        * (index[False, True] - index[True, False])
                        / n,
                    )
                )
    return rows


def num(x, signed=False, digits=1):
    x = round(x, digits) or 0
    return (f"{x:+.{digits}f}" if signed and x else f"{x:.{digits}f}").replace(".", ",")


def count_text(n):
    return f"{n:,}".replace(",", " ")


def common_panel(panel):
    """Keep the exact same pair and seed for every one of the 13 judges."""
    shared = {
        (pid, seed)
        for pid, seed in product(PAIRS, SEEDS)
        if all(
            rec.get((pid, seed, t, tag, mode), {}).get("choice_aligned")
            for rec in panel.values()
            for t, tag, mode in product(TEMPS, PROMPTS, MODES)
        )
    }
    if not shared:
        return 0, 0, {}
    filtered = {
        m: {k: v for k, v in rec.items() if k[:2] in shared} for m, rec in panel.items()
    }
    totals = np.array([collect(filtered[m], PROMPTS).sum(axis=0) for m in NAMES])
    result = {}
    for j, key in enumerate(MEASURES):
        if totals[0, j, 0]:
            result[key] = (100.0 * totals[:, j, 1:] / totals[:, j, :1]).mean(axis=0)
    return len(shared), len({pid for pid, _ in shared}), result


def robustness(stats, common):
    blocks, pairs, same = common
    raw = [
        sum(x["all_valid_agreement_pct"] for x in stats if x["temperature"] == t)
        / len(NAMES)
        for t in TEMPS
    ]

    def trace(x):
        return f"{num(x[0])}% → {num(x[1])}% ({num(x[1] - x[0], True)} п. п.)"

    lines = [
        "",
        "## Проверка влияния пропусков",
        "",
        "Если взять все распознанные решения без требования полного блока, среднее согласие "
        f"с людьми составляет {trace(raw)}.",
    ]
    if "seed_change" in same:
        lines.extend(
            [
                "",
                f"Во второй проверке оставили только полные блоки, общие для всех 13 моделей. "
                f"Осталось {blocks} из 250 сочетаний пары и seed. Они охватывают {pairs} пар из 50.",
                "",
                f"- Согласие с людьми — {trace(same['agreement'])}.",
                f"- Смена выбора при перестановке — {trace(same['order_change'])}.",
                f"- Расхождение при разных seed — {trace(same['seed_change'])}.",
                "",
                "Этот отбор уменьшает влияние разных знаменателей. Он также может оставить "
                "больше простых для моделей заданий, поэтому служит дополнительной проверкой.",
            ]
        )
    return lines


def interpretation(by, changes):
    rows = [
        r
        for (s, k, m), r in by.items()
        if s == "both" and k == "agreement" and m != "macro"
    ]
    up = sum(r["delta_pp"] > 0 for r in rows)
    down = sum(r["delta_pp"] < 0 for r in rows)
    more = sum(by["both", "seed_change", m]["delta_pp"] > 0 for m in NAMES)
    order = sum(by["both", "order_change", m]["delta_pp"] > 0 for m in NAMES)
    wins = [r for r in changes if r["change"] == "temperature"]

    def avg(key):
        return (
            100
            * sum(
                sum(r[key] for r in wins if r["model"] == m)
                / sum(r["n"] for r in wins if r["model"] == m)
                for m in NAMES
            )
            / len(NAMES)
        )

    unchanged = 13 - up - down
    ties = f" Число моделей без изменения — {unchanged}." if unchanged else ""
    repeat = "У всех 13 моделей" if more == 13 else f"У {more} из 13 моделей"
    return [
        "",
        "## Как поменялись решения",
        "",
        f"При повышении температуры у {down} из 13 моделей согласие с большинством снизилось, "
        f"у {up} выросло.{ties} "
        f"В среднем в {num(avg('gained'))}% случаев модель перешла к выбору большинства, "
        f"а в {num(avg('lost'))}% отошла от него. "
        "При этом тексты, порядок показа, инструкция и seed совпадали.",
        "",
        f"{repeat} выросла доля расхождений между seed. "
        f"У {order} из 13 увеличилась доля смен при перестановке. "
        "Эти числа показывают направление сдвига. Для оценки его величины и точности "
        "смотрите разности и доверительные интервалы.",
    ]


def markdown(measures, stats, changes, extra, common, effect, *, in_project=True):
    by = {(r["strategy"], r["metric"], r["model"]): r for r in measures}
    main = {metric: by["both", metric, "macro"] for metric in MEASURES}
    n = sum(r["responses"] for r in stats)
    valid = sum(r["valid"] for r in stats)
    used = sum(by["both", "agreement", m]["n_per_temp"] * 2 for m in NAMES)
    paid = math.fsum(r["cost_rub"] for r in stats)
    dependencies = (
        "[requirements.txt](requirements.txt)"
        if in_project
        else "`experiments/routerai_temperature/requirements.txt`"
    )
    collector = (
        "[Сбор оценок](collect.py)"
        if in_project
        else "Скрипт `experiments/routerai_temperature/collect.py`"
    )
    cost_text = f"По данным usage.cost серия стоила {num(paid, digits=2)} ₽."
    if extra is not None:
        cost_text += (
            f" Отдельно учтены четыре теста GigaChat 3 Pro на {num(extra, digits=2)} ₽. "
            "По цене первого прогона эта модель не помещалась в доступный бюджет вместе "
            "с остальными, её заменили на Mistral Small 3.2 до основного запуска. "
            f"Общая сумма по ответам составила {num(paid + extra, digits=2)} ₽."
        )
    preferred = (
        main["agreement"]["delta_pp"] < 0
        and main["order_change"]["delta_pp"] > 0
        and main["seed_change"]["delta_pp"] > 0
    )
    if preferred:
        recommendation = (
            "**Для этой задачи из двух режимов стоит выбрать T = 0,7.** "
            "В среднем модели чаще совпадали с людьми и реже меняли выбор при перестановке ответов "
            "или смене seed. Сравнение двух значений не определяет оптимальную температуру."
        )
    else:
        recommendation = (
            "Сравнение двух значений не определяет оптимальную температуру."
        )

    def shift(a):
        return f"{num(a['pct_07'])} → {num(a['pct_12'])}"

    def interval(a):
        return f"{num(a['delta_pp'], True)} [{num(a['low95'])} … {num(a['high95'])}]"

    def switches(m):
        rows = [r for r in changes if r["model"] == m and r["change"] == "temperature"]
        return (
            sum(r["gained"] + r["lost"] for r in rows) / sum(r["n"] for r in rows) * 100
        )

    def line(m):
        a, b, c = (by["both", q, m] for q in MEASURES[:3])
        count = a["n_per_temp"] if m != "macro" else "—"
        return f"| {a['label']} | {count} | {shift(a)} | {interval(a)} | {shift(b)} | {shift(c)} |"

    labels = [
        "Совпадение с большинством",
        "Смена текста при перестановке",
        "Расхождение между seed",
        "Выбор первого ответа",
        "Правило длины",
        "Совпадение при голосах 4:0",
        "Совпадение при голосах 3:1",
    ]
    lines = [
        "# Как температура меняет выбор LLM-судьи",
        "",
        recommendation,
        "",
        f"Через RouterAI получили {count_text(n)} ответов от 13 моделей. "
        f"При повышении температуры с 0,7 до 1,2 модели меняли выбранный текст в среднем в "
        f"{num(sum(map(switches, NAMES)) / 13)}% сопоставимых случаев. "
        f"Среднее согласие с большинством изменилось с {num(main['agreement']['pct_07'])}% "
        f"до {num(main['agreement']['pct_12'])}%. "
        "Учитываем оба порядка показа и обе инструкции.",
        "",
        "Модели оценивали 50 пар из исходной выборки проекта. Это отдельное сравнение "
        "доступных версий моделей. Его нельзя объединять с результатами 13 прежних судей на 200 парах.",
        "",
        "## Что изменилось в среднем по 13 моделям",
        "",
        "| Показатель | T = 0,7, % | T = 1,2, % | Изменение, п. п. [95% ДИ] |",
        "|---|---:|---:|---:|",
    ]
    for label, metric in zip(labels, MEASURES):
        a = main[metric]
        lines.append(
            f"| {label} | {num(a['pct_07'])} | {num(a['pct_12'])} | {interval(a)} |"
        )
    lines.extend(
        [
            "",
            "Сначала считали доли для каждой модели, затем брали среднее с равными весами. "
            "Интервал, который включает ноль, совместим с отсутствием изменения. "
            "У правила длины температуры нет. Оно даёт 28 совпадений из 50 на полной выборке. "
            "В таблице правило проверено на тех же блоках, которые вошли в расчёт для каждой модели.",
            *interpretation(by, changes),
            "",
            "## Результаты каждой модели",
            "",
            "Стрелка показывает переход от 0,7 к 1,2. В столбце N указано число сопоставимых решений "
            "при каждой температуре из 1 000 возможных. Чем реже меняется текст при перестановке или между "
            "seed, тем устойчивее выбор.",
            "",
            "| Модель | N | Согласие, % | Δ согласия, п. п. [95% ДИ] | Смена при перестановке, % | Расхождения между seed, % |",
            "|---|---:|---:|---:|---:|---:|",
            *[
                line(m)
                for m in sorted(
                    NAMES, key=lambda m: -by["both", "agreement", m]["pct_07"]
                )
            ],
            line("macro"),
            "",
            "## Как влияет инструкция",
            "",
            "Краткая инструкция просит выбрать более полезный и точный ответ. Подробная просит "
            "сначала отдельно проверить ошибки, выполнение задачи, полноту и ясность каждого ответа. "
            "Для сравнения берём одни и те же пары и seed.",
            "",
            "| Инструкция | Согласие, % | Смена при перестановке, % | Расхождения между seed, % |",
            "|---|---:|---:|---:|",
        ]
    )
    for strategy, label in (("direct", "Краткая"), ("rubric", "Пошаговая")):
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(shift(by[strategy, q, "macro"]) for q in MEASURES[:3])
            + " |"
        )
    brief, steps = effect["rates"]
    tied = "одной" if effect["tied"] == 1 else str(effect["tied"])
    lines.extend(
        [
            "",
            "Для каждой модели усреднили доли смен по двум температурам. "
            "При переходе от краткой инструкции к пошаговой доля смен "
            f"снизилась у {effect['decreased']} моделей, выросла у {effect['increased']} "
            f"и не изменилась у {tied}.",
            "",
            f"В среднем по 13 моделям доля смен составила {num(brief, digits=2)}% с краткой "
            f"инструкцией и {num(steps, digits=2)}% с пошаговой. Разница составила "
            f"{num(effect['delta'], True, 2)} п. п. (95% ДИ от {num(effect['low'], True, 2)} "
            f"до {num(effect['high'], True, 2)} п. п.). "
            + (
                "Интервал включает ноль. Устойчивого преимущества одной инструкции не обнаружили."
                if effect["low"] <= 0 <= effect["high"]
                else "Интервал не включает ноль."
            ),
            *robustness(stats, common),
            "",
            "## Что именно сравнивали",
            "",
            "- Взяли первые 50 пар из исходных 200 по порядку хешей. В 18 парах люди выбрали один ответ "
            "единогласно, в 32 голоса разделились 3:1. У двух пар общий запрос. Большинство людей служит "
            "ориентиром при оценке предпочтений и не гарантирует фактическую верность.",
            "- В каждом запросе судья видел инструкцию и два ответа без человеческих голосов. "
            "Пять значений seed — 11, 23, 42, 43 и 101. Порядок показа задан хешем, затем ответы меняются "
            "местами. В журнале сохраняется номер позиции и номер текста в исходной паре.",
            "- В каждой комбинации пары, модели и seed восемь ответов по двум инструкциям, двум температурам "
            "и двум порядкам. Чтобы сравнивать одни и те же наблюдения, в основные расчёты берём только "
            "полные блоки. Совпадение с большинством даёт 1, другой выбор даёт 0. Для проверки перестановки "
            "сравниваем выбранные тексты при одном seed. Для проверки повторяемости сравниваем все пары "
            "разных seed при том же порядке и инструкции. При пяти seed получается десять таких сравнений.",
            "- Доля выбора первого ответа измеряет предпочтение позиции. Смена текста после перестановки "
            "может отражать и случайность генерации. Измерить эффект порядка в отрыве от всех остальных "
            "факторов таким сравнением нельзя.",
            "- Для каждой модели закрепили одного провайдера. Передали seed и max_tokens = 32. "
            "GigaChat 4 сообщает и большие значения выходных токенов. Проверить внутреннее применение "
            "параметров и гарантировать воспроизводимость по seed на стороне провайдера нельзя.",
            f"- Для сравнения инструкций и температур использовали парный бутстрэп по {len(GROUPS)} "
            f"исходным запросам ({count_text(B)} повторов, seed {RNG_SEED}). "
            "При каждом повторе все пары, модели и режимы одного запроса попадают в выборку вместе. "
            "Интервалы описательные, без поправки за множественные сравнения. Они относятся к этому "
            "набору моделей. Пять повторов одной пары не дают пяти независимых заданий.",
            "",
            "## Покрытие и стоимость",
            "",
            f"Из {count_text(n)} ответов распознали {count_text(valid)} решений ({num(100 * valid / n, digits=2)}%). "
            f"Ответов без однозначного выбора — {n - valid}. "
            f"Из-за неполных блоков дополнительно исключены {valid - used} валидных ответов. "
            f"Итоговый расчёт использует {count_text(used)} решений. Нераспознанные ответы могут влиять на оценку. "
            "В coverage.csv приведено также согласие по всем распознанным решениям без отсева неполных блоков.",
            "",
            "Принимали целое 1 или 2 либо JSON с единственным полем choice и таким значением. "
            "Для JSON в тройных обратных кавычках сначала убирали оболочку. Свободный текст не интерпретировали. "
            "При ошибке API запрос повторяли. Ответы без однозначного выбора не заменяли.",
            "",
            cost_text,
            "",
            "[Все метрики и интервалы](metrics.csv) · [Смена решений](transitions.csv) · "
            "[Покрытие и расход](coverage.csv)"
            + (" · [Журнал оценок](journal.jsonl.gz)" if in_project else ""),
            "",
            "Данные взяты из [AlpacaEval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval), "
            "конфигурация `alpaca_farm_human_crossannotations`. "
            "Описание [параметров API](https://routerai.ru/docs/guides/overview/parameters) "
            "и [маршрутизации](https://routerai.ru/docs/guides/overview/provider-selection) RouterAI.",
            "",
            "Пересчёт по сохранённому журналу выполняется из корня проекта без сетевых вызовов. "
            f"Нужны Python 3.11+ и NumPy. Зависимости перечислены в {dependencies}.",
            "",
            "```bash",
            "python experiments/routerai_temperature/report.py",
            "python -B experiments/routerai_temperature/test_panel.py",
            "```",
            "",
            f"{collector} без аргументов проверяет план и не отправляет запросов. "
            "Для отдельной платной серии через RouterAI нужны requests, переменная окружения "
            "`K06_API_KEY`, флаги `--live` и `--budget` с лимитом в рублях. "
            "Новый журнал сохраняется в `tmp/routerai_repeat` отдельно от исходного. "
            "Для пересчёта укажите `--input tmp/routerai_repeat/journal.jsonl`. "
            "По умолчанию отдельный отчёт появится в папке `report` рядом с новым журналом.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    frozen = HERE / "journal.jsonl.gz"
    parser.add_argument("--input", type=Path, default=frozen)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    archived = args.input.resolve() == frozen and not args.partial
    if args.out is None:
        args.out = HERE if archived else args.input.parent / "report"
    if not archived and args.out.resolve() == HERE:
        parser.error("Use a separate --out directory for a new or partial journal")
    panel = load(args.input)
    if not args.partial and (
        len(panel) != 13 or any(len(panel[m]) != 2000 for m in NAMES)
    ):
        raise ValueError("Missing trials")
    extra = None
    if archived:
        extra = math.fsum(
            json.loads(line)["cost"]
            for line in (HERE / "preflight.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    metrics = []
    effect = summarize(panel, metrics)
    stats = coverage(panel)
    changes = transitions(panel)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "metrics.csv", metrics)
    write_csv(args.out / "coverage.csv", stats)
    write_csv(args.out / "transitions.csv", changes)
    note = markdown(
        metrics,
        stats,
        changes,
        extra,
        common_panel(panel),
        effect,
        in_project=args.out.resolve() == HERE,
    )
    if args.partial:
        note = "**ЧЕРНОВИК. НЕПОЛНАЯ СЕРИЯ.**\n\n" + note
    (args.out / "results.md").write_text(note, encoding="utf-8")
    print(note[:1250])


if __name__ == "__main__":
    main()
