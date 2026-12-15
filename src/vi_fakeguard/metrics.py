"""Classification metrics and a paired bootstrap that resamples whole articles.

ViFactCheck writes several claims per source article, so claims are not independent: resampling
single claims would give confidence intervals that are too narrow.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Sequence


def _check(*columns: Sequence) -> None:
    lengths = {len(c) for c in columns}
    if len(lengths) != 1:
        raise ValueError(f"inputs differ in length: {sorted(lengths)}")
    if lengths == {0}:
        raise ValueError("inputs are empty")


def accuracy(gold: Sequence[int], pred: Sequence[int]) -> float:
    _check(gold, pred)
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def per_label_f1(gold: Sequence[int], pred: Sequence[int], labels: Sequence[int]) -> list[float]:
    """F1 of each label in ``labels``, in that order. A label never gold nor predicted scores 0."""
    _check(gold, pred)
    if not labels:
        raise ValueError("labels is empty")
    unknown = (set(gold) | set(pred)) - set(labels)
    if unknown:
        raise ValueError(f"values outside labels: {sorted(unknown)}")
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        wrong = sum((g == label) != (p == label) for g, p in zip(gold, pred, strict=True))
        scores.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return scores


def macro_f1(gold: Sequence[int], pred: Sequence[int], labels: Sequence[int]) -> float:
    """Unweighted mean of per-label F1.

    ``labels`` is explicit so that a model which never predicts one class is still penalised, and
    so that bootstrap resamples keep the same set of classes.
    """
    scores = per_label_f1(gold, pred, labels)
    return sum(scores) / len(scores)


def paired_group_bootstrap(
    gold: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    groups: Sequence[Hashable],
    labels: Sequence[int],
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """95% percentile interval of macro-F1(b) - macro-F1(a), resampling groups with replacement."""
    _check(gold, pred_a, pred_b, groups)
    rows_by_group: dict[Hashable, list[int]] = {}
    for row, group in enumerate(groups):
        rows_by_group.setdefault(group, []).append(row)
    clusters = list(rows_by_group.values())
    if len(clusters) < 2:
        raise ValueError("need at least two groups")

    def delta(rows: Sequence[int]) -> float:
        y = [gold[i] for i in rows]
        return macro_f1(y, [pred_b[i] for i in rows], labels) - macro_f1(
            y, [pred_a[i] for i in rows], labels
        )

    rng = random.Random(seed)
    samples = sorted(
        delta([row for cluster in rng.choices(clusters, k=len(clusters)) for row in cluster])
        for _ in range(resamples)
    )
    return {
        "delta": delta(range(len(gold))),
        "low": samples[int(0.025 * (resamples - 1))],
        "high": samples[round(0.975 * (resamples - 1))],
    }


def _clusters(groups: Sequence[Hashable]) -> list[list[int]]:
    rows_by_group: dict[Hashable, list[int]] = {}
    for row, group in enumerate(groups):
        rows_by_group.setdefault(group, []).append(row)
    clusters = list(rows_by_group.values())
    if len(clusters) < 2:
        raise ValueError("need at least two groups")
    return clusters


def group_bootstrap_mean(
    values: Sequence[float], groups: Sequence[Hashable], resamples: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Mean of ``values`` with a 95% percentile interval, resampling groups with replacement."""
    _check(values, groups)
    clusters = _clusters(groups)
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        rows = [r for c in rng.choices(clusters, k=len(clusters)) for r in c]
        samples.append(sum(values[r] for r in rows) / len(rows))
    samples.sort()
    return {
        "value": sum(values) / len(values),
        "low": samples[int(0.025 * (resamples - 1))],
        "high": samples[round(0.975 * (resamples - 1))],
    }


def group_bootstrap_rate_difference(
    outcome: Sequence[int],
    flag: Sequence[bool],
    groups: Sequence[Hashable],
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Mean outcome among flagged rows minus among unflagged rows, with a 95% group interval.

    Resamples in which one side is empty are skipped; how many were used is returned.
    """
    _check(outcome, flag, groups)

    def diff(rows: Sequence[int]) -> float | None:
        on = [outcome[r] for r in rows if flag[r]]
        off = [outcome[r] for r in rows if not flag[r]]
        if not on or not off:
            return None
        return sum(on) / len(on) - sum(off) / len(off)

    full = diff(range(len(outcome)))
    if full is None:
        raise ValueError("need both flagged and unflagged rows")
    clusters = _clusters(groups)
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        d = diff([r for c in rng.choices(clusters, k=len(clusters)) for r in c])
        if d is not None:
            samples.append(d)
    samples.sort()
    n = len(samples)
    return {
        "delta": full,
        "low": samples[int(0.025 * (n - 1))],
        "high": samples[round(0.975 * (n - 1))],
        "resamples_used": n,
    }
