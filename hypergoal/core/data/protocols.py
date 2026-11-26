"""Lightweight data protocols.

This module contains protocol-only definitions that must remain importable without triggering
heavy optional backends (e.g., HF datasets / pandas).
"""

from __future__ import annotations

from collections.abc import Mapping as ABCMapping
from typing import Iterator, Mapping, Protocol, Sequence, overload, runtime_checkable

from hypergoal.core.data.schema import DataSchema


@runtime_checkable
class DataSource(Protocol):
    """A sequence-like dataset of samples with an associated DataSchema."""

    @property
    def schema(self) -> DataSchema: ...

    def __len__(self) -> int: ...

    @overload
    def __getitem__(self, idx: int) -> Mapping[str, object]: ...

    @overload
    def __getitem__(self, idx: slice) -> "DataSource": ...

    def __iter__(self) -> Iterator[Mapping[str, object]]: ...

    def select(self, indices: Sequence[int]) -> "DataSource": ...

    def column(self, name: str) -> Sequence[object]: ...

    @property
    def num_rows(self) -> int: ...

    @property
    def column_names(self) -> list[str]: ...


def coerce_row_mapping(row: object) -> dict[str, object]:
    """Coerce a row-like object into a `dict[str, object]`.

    Raises:
        TypeError: If `row` is not a mapping, or its keys are not strings.
    """

    if not isinstance(row, ABCMapping):
        raise TypeError(f"Expected row to be a mapping, got {type(row)!r}.")

    out: dict[str, object] = {}
    for key, value in row.items():
        if not isinstance(key, str):
            raise TypeError(
                "Expected row to be a mapping with `str` keys "
                f"(got key {key!r} of type {type(key)!r})."
            )
        out[key] = value
    return out
