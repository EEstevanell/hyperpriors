"""Metrics-specific exceptions."""

from __future__ import annotations


class MetricError(ValueError):
    """Base class for metric-related errors."""


class UnknownMetricError(MetricError):
    """Raised when a metric name cannot be found in the registry."""


class UnregisteredMetricError(MetricError):
    """Raised when a callable metric was not registered with `@metric`."""


class MetricMismatchError(MetricError):
    """Raised when a metric reference conflicts with registry state."""


class MetricTypeMismatchError(MetricError):
    """Raised when metric parameter types cannot be satisfied by available types."""
