"""Built-in classification metrics.

These are dependency-light implementations intended to be usable without sklearn.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence, cast

from hypergoal.metrics.decorator import metric
from hypergoal.types import Target, Vector


def _as_list(x: Sequence[object] | Iterable[object]) -> list[object]:
    return list(x) if not isinstance(x, list) else x


@metric(maximize=True)
def accuracy(y_ref: Target[Vector], y_pred: Vector) -> float:
    yt = _as_list(cast(Sequence[object], y_ref))
    yp = _as_list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("accuracy: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("accuracy: y_ref and y_pred must have the same length.")
    correct = sum(1 for a, b in zip(yt, yp, strict=True) if a == b)
    return correct / len(yt)


def _per_class_counts(
    y_true: list[object], y_pred: list[object]
) -> dict[object, tuple[int, int, int]]:
    """Return per-class (tp, fp, fn)."""

    classes = set(y_true) | set(y_pred)
    counts: dict[object, tuple[int, int, int]] = {}
    for c in classes:
        tp = sum(
            1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == c and yp == c
        )
        fp = sum(
            1 for yt, yp in zip(y_true, y_pred, strict=True) if yt != c and yp == c
        )
        fn = sum(
            1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == c and yp != c
        )
        counts[c] = (tp, fp, fn)
    return counts


def _precision_recall_f1(*, tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


@metric(maximize=True)
def precision(y_ref: Target[Vector], y_pred: Vector) -> float:
    yt = _as_list(cast(Sequence[object], y_ref))
    yp = _as_list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("precision: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("precision: y_ref and y_pred must have the same length.")
    counts = _per_class_counts(yt, yp)
    # Macro precision (common default).
    precs = [
        _precision_recall_f1(tp=tp, fp=fp, fn=fn)[0] for tp, fp, fn in counts.values()
    ]
    return sum(precs) / len(precs) if precs else 0.0


@metric(maximize=True)
def recall(y_ref: Target[Vector], y_pred: Vector) -> float:
    yt = _as_list(cast(Sequence[object], y_ref))
    yp = _as_list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("recall: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("recall: y_ref and y_pred must have the same length.")
    counts = _per_class_counts(yt, yp)
    recs = [
        _precision_recall_f1(tp=tp, fp=fp, fn=fn)[1] for tp, fp, fn in counts.values()
    ]
    return sum(recs) / len(recs) if recs else 0.0


@metric(maximize=True)
def f1_macro(y_ref: Target[Vector], y_pred: Vector) -> float:
    yt = _as_list(cast(Sequence[object], y_ref))
    yp = _as_list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("f1_macro: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("f1_macro: y_ref and y_pred must have the same length.")
    counts = _per_class_counts(yt, yp)
    f1s = [
        _precision_recall_f1(tp=tp, fp=fp, fn=fn)[2] for tp, fp, fn in counts.values()
    ]
    return sum(f1s) / len(f1s) if f1s else 0.0


@metric(maximize=True)
def f1_weighted(y_ref: Target[Vector], y_pred: Vector) -> float:
    yt = _as_list(cast(Sequence[object], y_ref))
    yp = _as_list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("f1_weighted: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("f1_weighted: y_ref and y_pred must have the same length.")

    counts = _per_class_counts(yt, yp)
    supports = Counter(yt)
    total = len(yt)
    if total == 0:
        return 0.0

    weighted = 0.0
    for c, (tp, fp, fn) in counts.items():
        _, _, f1 = _precision_recall_f1(tp=tp, fp=fp, fn=fn)
        weighted += (supports[c] / total) * f1
    return weighted
