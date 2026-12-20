"""K06 temperature panel, only RouterAI. No credentials in files or output."""

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import threading
import time
from pathlib import Path


HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_trials as rt  # noqa: E402

URL = "https://routerai.ru/api/v1/"
SEEDS = [11, 23, 42, 43, 101]
TEMPS = [0.7, 1.2]
MODELS = json.loads((HOME / "routes.json").read_text(encoding="utf-8"))
WORK = ROOT / "tmp" / "routerai_repeat"
JOURNAL = WORK / "journal.jsonl"
EVENTS = WORK / "errors.jsonl"
PAIRS = rt.sample()[:50]
CTX = threading.local()


def session():
    if not hasattr(CTX, "client"):
        import requests

        c = requests.Session()
        c.trust_env = False
        c.headers.update({"Authorization": "Bearer " + os.environ["K06_API_KEY"]})
        CTX.client = c
    return CTX.client


def credits():
    a = session().get(URL + "credits", timeout=15, allow_redirects=False)
    a.raise_for_status()
    return float(a.json()["data"]["credits"])


def metadata(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def one(job):
    pair, s, seed, t, mode, name = job
    prompt, swap = rt.presented(pair, mode, s)
    tag = MODELS[name]
    payload = dict(
        model=name,
        temperature=t,
        seed=seed,
        max_tokens=32,
        stream=False,
        messages=[{"role": "user", "content": prompt}],
        provider=dict(only=[tag], allow_fallbacks=False),
    )
    result = dict(
        model=name,
        temperature=t,
        seed=seed,
        mode=mode,
        strategy=s,
        pair_id=pair.pair_id,
        presented_swapped=swap,
        human_majority=pair.majority,
        agreement=pair.agreement,
        prompt_sha256=metadata(prompt),
        route=tag,
        utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    )
    start = time.monotonic()
    try:
        r = session().post(
            URL + "chat/completions",
            json=payload,
            timeout=(8, 65),
            allow_redirects=False,
        )
        result["status"] = r.status_code
        result["seconds"] = round(time.monotonic() - start, 3)
        data = r.json()
        if r.status_code != 200 or data.get("error"):
            msg = str(data.get("error") or data.get("detail") or "")[:400].lower()
            result["error"] = [
                x
                for x in (
                    "provider",
                    "model",
                    "temperature",
                    "only",
                    "rate",
                    "seed",
                    "limit",
                    "unsupported",
                    "max_tokens",
                    "balance",
                    "available",
                    "endpoint",
                    "blocked",
                    "timed out",
                )
                if x in msg
            ] or ["api"]
            result["backoff"] = (
                r.headers.get("Retry-After", "")[:7]
                if r.headers.get("Retry-After", "").isdigit()
                else ""
            )
            return result
        usage = data.get("usage") or {}
        if usage.get("cost") is not None:
            cost = float(usage["cost"])
            if math.isfinite(cost) and cost >= 0:
                result["cost"] = cost
        item = data["choices"][0]
        content = item["message"].get("content") or ""
        raw = content if isinstance(content, str) else ""
        choice = rt.parse_choice(raw)
        wrapped = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```", raw.strip(), flags=re.S | re.I
        )
        if wrapped and choice is None:
            choice = rt.parse_choice(wrapped.group(1))
        result.update(
            choice_presented=choice,
            choice_aligned=3 - choice if choice and swap else choice,
            provider=data.get("provider") or tag,
            version=data.get("model"),
            response_sha256=metadata(raw),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            finish=item.get("finish_reason"),
            fenced=bool(wrapped),
        )
        if "cost" not in result:
            result["unknown_price"] = list(usage)
    except Exception as e:
        result["error"] = type(e).__name__
    return result


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def group(row):
    return (
        row["pair_id"],
        row["strategy"],
        row["seed"],
        row["temperature"],
        row["mode"],
        row["model"],
    )


def jobs():
    rng = random.Random(606)
    for seed in SEEDS:
        for i, pair in enumerate(PAIRS):
            for strat in ("direct", "rubric"):
                matrix = list(itertools.product(TEMPS, ("base", "swap")))
                rng.shuffle(matrix)
                for t, mode in matrix:
                    names = list(MODELS)
                    rng.shuffle(names)
                    for name in names:
                        yield pair, strat, seed, t, mode, name


def key(job):
    return (job[0].pair_id, *job[1:])


def prior_cost(prior):
    """Keep earlier answers and refuse to spend against an unknown balance."""
    for line, row in enumerate(prior, 1):
        cost = row.get("cost")
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            raise ValueError(
                f"Missing or invalid cost in {JOURNAL.name}, line {line}. "
                "Check the charge in RouterAI and record the actual cost before resuming."
            )
    return math.fsum(r["cost"] for r in prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Make paid requests to RouterAI"
    )
    parser.add_argument("--workers", type=int, default=14, choices=range(1, 33))
    parser.add_argument(
        "--budget", type=float, help="Local ruble limit, including resumed calls"
    )
    args = parser.parse_args()
    planned = list(jobs())
    if not len({key(j) for j in planned}) == len(planned) == 26000:
        raise ValueError("Unexpected panel size")
    if not args.live:
        print(
            "Dry run: 13 models, 50 pairs, 5 seeds, 2 temperatures, "
            "2 prompts, 2 orders. 26000 calls planned, none sent."
        )
        return
    if not args.budget or not 0 < args.budget <= 350:
        parser.error(
            "--live requires --budget in (0, 350] and a separate capped RouterAI key"
        )
    if not os.getenv("K06_API_KEY"):
        parser.error("Set K06_API_KEY for RouterAI")
    WORK.mkdir(exist_ok=True, parents=True)
    prior = list(rows(JOURNAL))
    keys = {group(r) for r in prior}
    if len(keys) != len(prior) or not keys.issubset({key(j) for j in planned}):
        raise ValueError("Check existing panel")
    try:
        paid = prior_cost(prior) + math.fsum(r.get("cost", 0) for r in rows(EVENTS))
    except ValueError as exc:
        parser.error(str(exc))
    limit = min(args.budget, paid + credits() - 2)
    tasks = [j for j in planned if key(j) not in keys]
    with cf.ThreadPoolExecutor(args.workers) as pool:
        while tasks:
            # Leave room for in-flight calls at the study tariffs. Enforce a service cap too.
            count = min(args.workers, int((limit - paid) / 0.55), len(tasks))
            if count <= 0:
                print("Local limit reached")
                return
            batch = tasks[:count]
            del tasks[:count]
            stop = False
            pause = 0
            for row in pool.map(one, batch):
                paid += row.get("cost", 0)
                if "error" in row:
                    append(EVENTS, row)
                    stop |= row.get("status") in (401, 402, 403, 400)
                    pause = max(pause, int(row.get("backoff") or 2))
                else:
                    append(JOURNAL, row)
                    keys.add(group(row))
                    stop |= "cost" not in row
            if stop:
                parser.error(
                    "Stopped after saving this batch. Check access, API status and billing."
                )
            if pause:
                time.sleep(min(300, pause))
            if len(keys) % 500 < count:
                limit = min(limit, paid + credits() - 2)
                print(len(keys), "responses,", round(paid, 3), "RUB")
    print(
        "Saved",
        len(keys),
        "of 26000. Re-run to fill API errors without duplicating responses.",
    )


if __name__ == "__main__":
    main()
