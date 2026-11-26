"""Metric resolver."""

from __future__ import annotations

from typing import Callable

from hypergoal.metrics.exceptions import (
    MetricMismatchError,
    UnknownMetricError,
    UnregisteredMetricError,
)
from hypergoal.metrics.registry import METRIC_REGISTRY, MetricRegistry
from hypergoal.metrics.spec import MetricSpec


class MetricResolver:
    """Resolve metric references (str or callable) to MetricSpec."""

    def __init__(self, registry: MetricRegistry = METRIC_REGISTRY) -> None:
        self._registry = registry

    def resolve(self, ref: str | Callable[..., float]) -> MetricSpec:
        if isinstance(ref, str):
            spec = self._registry.get(ref)
            if spec is None:
                raise UnknownMetricError(
                    f"Unknown metric '{ref}'. Did you forget to import the module "
                    "that defines it or add the @metric decorator?"
                )
            return spec

        spec_obj = getattr(ref, "_metric_spec", None)
        if spec_obj is None:
            raise UnregisteredMetricError(
                f"Function '{getattr(ref, '__name__', repr(ref))}' is not registered. "
                "Add the @metric decorator."
            )
        if not isinstance(spec_obj, MetricSpec):
            raise TypeError(
                f"Function '{getattr(ref, '__name__', repr(ref))}' has an invalid "
                f"_metric_spec attribute (got {type(spec_obj)})."
            )

        registered = self._registry.get(spec_obj.name)
        if registered is not None and registered.module != spec_obj.module:
            raise MetricMismatchError(
                f"Metric '{spec_obj.name}' mismatch: passed function from {spec_obj.module}, "
                f"but registry has {registered.module}."
            )
        return spec_obj
