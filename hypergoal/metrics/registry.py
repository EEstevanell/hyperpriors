"""Metric registry.

Metrics are keyed by their simple name (e.g. "accuracy"). Names must be globally unique.
The registry is a singleton and must be populated by importing modules that define metrics.
"""

from __future__ import annotations

from threading import Lock

from hypergoal.metrics.spec import MetricSpec


class MetricRegistry:
    """Thread-safe singleton registry for MetricSpec objects."""

    _instance: "MetricRegistry | None" = None
    _instance_lock: Lock = Lock()
    _metrics: dict[str, MetricSpec]
    _lock: Lock

    def __new__(cls) -> "MetricRegistry":
        with cls._instance_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._metrics = {}
                inst._lock = Lock()
                cls._instance = inst
        return cls._instance

    def register(self, spec: MetricSpec) -> None:
        """Register a metric spec.

        If a name is already registered from a different module, fail explicitly.
        """

        with self._lock:
            existing = self._metrics.get(spec.name)
            if existing is not None and existing.module != spec.module:
                raise ValueError(
                    f"Metric '{spec.name}' already registered from {existing.module}; "
                    f"cannot re-register from {spec.module}."
                )
            self._metrics[spec.name] = spec

    def get(self, name: str) -> MetricSpec | None:
        return self._metrics.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._metrics

    def _reset_for_testing(self) -> None:
        """Reset the registry contents (tests only)."""

        with self._lock:
            self._metrics.clear()


METRIC_REGISTRY = MetricRegistry()
