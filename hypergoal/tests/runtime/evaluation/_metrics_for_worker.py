from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from hypergoal.metrics import metric
from hypergoal.types import Target, Vector


@metric(maximize=True)
def toy_worker_accuracy(y_ref: Target[Vector], y_pred: Vector) -> float:
    """Toy metric used to validate worker-side metric module imports."""

    yt = list(cast(Sequence[object], y_ref))
    yp = list(cast(Sequence[object], y_pred))
    if len(yt) == 0:
        return 0.0
    if len(yt) != len(yp):
        raise ValueError(
            "toy_worker_accuracy: y_ref and y_pred must have the same length."
        )
    correct = sum(1 for a, b in zip(yt, yp, strict=True) if a == b)
    return correct / len(yt)
