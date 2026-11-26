"""Metric specification.

`MetricSpec` is designed to be serializable by name+module and resolvable in worker processes.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Callable, cast


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Serializable metric specification (no function references)."""

    name: str
    module: str
    maximize: bool
    signature: dict[str, type]

    def resolve(self) -> Callable[..., float]:
        """Resolve the underlying metric function via importlib."""

        mod = import_module(self.module)
        fn = getattr(mod, self.name)
        if not callable(fn):
            raise TypeError(
                f"Resolved metric {self.module}.{self.name} is not callable "
                f"(got {type(fn)})."
            )
        return cast(Callable[..., float], fn)
