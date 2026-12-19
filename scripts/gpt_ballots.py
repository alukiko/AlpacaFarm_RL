"""Read blind GPT ballots and align position choices with the original texts."""

import re
from pathlib import Path

from blind_packets import BALLOTS, BATCH, JUDGES, MODES
from run_trials import presented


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


def load_ballots(alias, pairs, *, allow_missing=False):
    rows = []
    for session, (mode, variant) in enumerate(MODES.items(), 1):
        path = BALLOTS / f"{alias}_{session}.txt"
        choices = read_choices(path, len(pairs), allow_missing=allow_missing)
        for index, (pair, choice) in enumerate(zip(pairs, choices, strict=True), 1):
            rows.append(
                {
                    "model": JUDGES[alias],
                    "provider": "codex",
                    "packet": variant + f"{(index - 1) // BATCH + 1:02d}",
                    "id": index,
                    **align(pair, mode, choice),
                }
            )
    return rows
