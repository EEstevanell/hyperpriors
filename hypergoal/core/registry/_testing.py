"""Test-only helpers for the registry.

We intentionally keep these helpers out of the public import surface.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.registry.registry import _ALIASES, _REGISTRY, register_algorithm


def clear_registry() -> None:
    """Clear global registry state (tests only)."""

    _REGISTRY.clear()
    _ALIASES.clear()


@contextmanager
def isolated_registry(*algorithms: type[Algorithm]) -> Iterator[None]:
    """Hold a registry of only ``algorithms``, restoring the previous one on exit (tests only)."""

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        for algorithm in algorithms:
            register_algorithm()(algorithm)
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)
