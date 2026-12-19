"""Order-invariant decisions from signed, text-aligned votes. Pure Python 3.11."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

Votes = tuple[int, ...]


def vote(first: int | None, second: int | None) -> int:
    """Return +1 for text 1, -1 for text 2 and 0 for abstention or a change."""
    if first is None or first != second:
        return 0
    if first not in (1, 2):
        raise ValueError("Invalid aligned text")
    return 1 if first == 1 else -1


def choice(score: float) -> int | None:
    if abs(score) < 1e-12:
        return None
    return 1 if score > 0 else 2


def cascade(votes: Votes, margin: int) -> tuple[int | None, int]:
    """The first voter judges twice. Only unresolved pairs reach the rest."""
    if margin < 1:
        raise ValueError("Require a positive winning margin")
    if votes[0]:
        return choice(votes[0]), 2
    total = sum(votes[1:])
    decision = choice(total) if abs(total) >= margin else None
    return decision, 2 * len(votes)


def fold_id(instruction: str, folds: int = 5) -> int:
    # Keep copies of a question together, even across whitespace variants.
    canonical = " ".join(instruction.split()).encode("utf-8")
    return int.from_bytes(hashlib.sha256(canonical).digest(), "big") % folds


def logit(weights: Sequence[float], row: Votes) -> float:
    return sum(w * v for w, v in zip(weights, row, strict=True))


def fit(
    rows: Sequence[Votes], labels: Sequence[int], penalty: float = 0.1
) -> list[float]:
    """Minimize mean logistic loss + penalty * ||w||²/2 with no intercept.

    Sign reversal of every vote must reverse the decision. A constant step
    uses the Hessian bound (dimension / 4 + penalty) for votes in [-1, 1].
    """
    if not rows or len(rows) != len(labels) or penalty <= 0:
        raise ValueError("Expected paired training data and positive regularization")
    width = len(rows[0])
    if not width or any(len(row) != width or set(row) - {-1, 0, 1} for row in rows):
        raise ValueError("Each voter must contribute one signed vote")
    if set(labels) - {1, 2}:
        raise ValueError("Missing or invalid human labels")

    weights = [0.0] * width
    step = 1 / (width / 4 + penalty)
    for _ in range(1500):
        gradient = [0.0] * width
        for row, y in zip(rows, labels, strict=True):
            residual = 1 / (1 + math.exp(-logit(weights, row))) - (y == 1)
            for i, v in enumerate(row):
                gradient[i] += v * residual
        gradient = [
            g / len(rows) + penalty * w for g, w in zip(gradient, weights, strict=True)
        ]
        if max(map(abs, gradient)) < 1e-9:
            return weights
        weights = [w - step * g for w, g in zip(weights, gradient, strict=True)]
    raise ArithmeticError("Logistic regression did not converge")


def cross_fit(rows: list[Votes], labels: list[int], folds: list[int]):
    """Give each held-out question exactly one score, without its own labels."""
    if len(set(folds)) < 2 or not len(folds) == len(rows) == len(labels):
        raise ValueError("Expected at least two nonempty folds")
    weights = {}
    scores = [0.0] * len(rows)
    for fold in sorted(set(folds)):
        train = [i for i, f in enumerate(folds) if f != fold]
        weights[fold] = fit([rows[i] for i in train], [labels[i] for i in train])
        for i, f in enumerate(folds):
            if f == fold:
                scores[i] = logit(weights[fold], rows[i])
    return scores, weights
