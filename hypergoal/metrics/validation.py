"""Fail-fast metric validation."""

from __future__ import annotations

from hypergoal.metrics.exceptions import MetricTypeMismatchError
from hypergoal.metrics.spec import MetricSpec


def can_satisfy_type(*, required: type, available: set[type]) -> bool:
    """Return True if any available type can satisfy `required` via semantic subtyping."""

    return any(issubclass(having, required) for having in available)


def validate_metric_satisfiable(
    *, spec: MetricSpec, available_types: set[type]
) -> None:
    """Validate that all metric parameters can be satisfied by available types.

    Args:
        spec: Metric specification.
        available_types: Available semantic types (from data schema + known pipeline outputs).

    Raises:
        MetricTypeMismatchError: If any parameter type cannot be satisfied.
    """

    missing: list[tuple[str, type]] = []
    for name, required in spec.signature.items():
        if not can_satisfy_type(required=required, available=available_types):
            missing.append((name, required))

    if not missing:
        return

    missing_str = ", ".join(f"{p}: {t.__name__}" for p, t in missing)
    avail_str = ", ".join(sorted(t.__name__ for t in available_types))
    raise MetricTypeMismatchError(
        f"Metric '{spec.name}' cannot be satisfied. Missing: {missing_str}. "
        f"Available types: [{avail_str}]."
    )
