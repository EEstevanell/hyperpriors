"""Built-in regression metrics.

These are dependency-light implementations intended to be usable without sklearn.
"""

from __future__ import annotations

import math
from typing import Sequence, SupportsFloat, cast

from hypergoal.metrics.decorator import metric
from hypergoal.types import Target, VectorContinuous


def _as_floats(x: Sequence[object]) -> list[float]:
    out: list[float] = []
    for v in x:
        try:
            out.append(float(cast(SupportsFloat, v)))
        except TypeError as e:
            raise TypeError(f"Expected numeric values, got {v!r}.") from e
    return out


@metric(maximize=False)
def mse(y_ref: Target[VectorContinuous], y_pred: VectorContinuous) -> float:
    yt = _as_floats(cast(Sequence[object], y_ref))
    yp = _as_floats(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("mse: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("mse: y_ref and y_pred must have the same length.")
    return sum((a - b) ** 2 for a, b in zip(yt, yp, strict=True)) / len(yt)


@metric(maximize=False)
def mae(y_ref: Target[VectorContinuous], y_pred: VectorContinuous) -> float:
    yt = _as_floats(cast(Sequence[object], y_ref))
    yp = _as_floats(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("mae: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("mae: y_ref and y_pred must have the same length.")
    return sum(abs(a - b) for a, b in zip(yt, yp, strict=True)) / len(yt)


@metric(maximize=False)
def rmse(y_ref: Target[VectorContinuous], y_pred: VectorContinuous) -> float:
    return math.sqrt(mse(y_ref, y_pred))


@metric(maximize=True)
def r2(y_ref: Target[VectorContinuous], y_pred: VectorContinuous) -> float:
    yt = _as_floats(cast(Sequence[object], y_ref))
    yp = _as_floats(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        raise ValueError("r2: y_ref is empty.")
    if len(yt) != len(yp):
        raise ValueError("r2: y_ref and y_pred must have the same length.")

    mean = sum(yt) / len(yt)
    ss_res = sum((a - b) ** 2 for a, b in zip(yt, yp, strict=True))
    ss_tot = sum((a - mean) ** 2 for a in yt)
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)
