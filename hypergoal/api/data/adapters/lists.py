"""Python sequence ("lists") adapter."""

from __future__ import annotations

from collections.abc import Sequence


def is_list_like(values: object) -> bool:
    """Return True if `values` is a supported python sequence of samples."""

    return isinstance(values, Sequence) and not isinstance(values, (str, bytes))


def to_list(values: Sequence[object]) -> list[object]:
    """Convert a python sequence to a concrete list."""

    return list(values)
