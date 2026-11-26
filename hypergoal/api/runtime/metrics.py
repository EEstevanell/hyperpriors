"""Metric resolution helpers for AutoML runtime."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

from hypergoal.metrics import MetricResolver
from hypergoal.metrics.spec import MetricSpec

MetricRef = str | Callable[..., float]


def resolve_metrics(refs: Sequence[MetricRef]) -> list[MetricSpec]:
    resolver = MetricResolver()
    return [resolver.resolve(ref) for ref in refs]
