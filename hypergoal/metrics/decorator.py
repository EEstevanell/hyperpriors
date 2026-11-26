"""Metric decorator."""

from __future__ import annotations

import inspect
from typing import Callable, ParamSpec, get_type_hints

from hypergoal.metrics.registry import METRIC_REGISTRY
from hypergoal.metrics.spec import MetricSpec

P = ParamSpec("P")


def metric(*, maximize: bool) -> Callable[[Callable[P, float]], Callable[P, float]]:
    """Decorator registering a metric function.

    Args:
        maximize: Whether higher values are better by default.

    Returns:
        A decorator that registers a callable metric.
    """

    def decorator(fn: Callable[P, float]) -> Callable[P, float]:
        if fn.__module__ == "__main__":
            raise ValueError(
                f"Metric '{fn.__name__}' is defined in __main__ and is not importable. "
                "Define metrics in an importable module so worker processes can resolve them."
            )

        sig = inspect.signature(fn)
        for p in sig.parameters.values():
            if p.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                raise ValueError(
                    f"Metric '{fn.__name__}' must not use *args/**kwargs; "
                    "use explicit, annotated parameters."
                )

        try:
            hints = get_type_hints(fn, globalns=fn.__globals__)
        except Exception as e:
            raise TypeError(
                f"{fn.__name__} type annotations could not be resolved. "
                "Ensure referenced types are importable in the module namespace."
            ) from e

        ret = hints.get("return")
        if ret is None:
            raise ValueError(
                f"Metric '{fn.__name__}' must have a return type annotation."
            )
        if ret is not float:
            raise ValueError(f"Metric '{fn.__name__}' must return float (got {ret!r}).")

        signature: dict[str, type] = {}
        for name in sig.parameters:
            t = hints.get(name)
            if t is None:
                raise ValueError(
                    f"Metric '{fn.__name__}' parameter '{name}' must be type-annotated."
                )
            if not isinstance(t, type):
                raise ValueError(
                    f"Metric '{fn.__name__}' parameter '{name}' annotation must be a type "
                    f"(got {t!r})."
                )
            signature[name] = t

        spec = MetricSpec(
            name=fn.__name__,
            module=fn.__module__,
            maximize=maximize,
            signature=signature,
        )
        METRIC_REGISTRY.register(spec)

        # Attach the spec to the function for resolution-by-reference.
        setattr(fn, "_metric_spec", spec)
        return fn

    return decorator
