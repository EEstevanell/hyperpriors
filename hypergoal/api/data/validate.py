"""Best-effort semantic validation for `AutoML.prepare(...)`.

This module validates that the *column/batch objects* extracted from a normalized `DataSource`
are compatible with the declared semantic types.

Design goals:
- fail-fast with actionable errors on obvious mismatches,
- delegate semantics to the typesystem (`SemanticType.validate`),
- bounded and deterministic sampling (avoid O(n) scans on large datasets).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from hypergoal.api.data.names import input_column_names
from hypergoal.core.data import DataSource
from hypergoal.core.typesystem.base import SemanticType

DEFAULT_SAMPLE_K: Final[int] = 32


def validate_fit_semantics(
    *,
    data: DataSource,
    input_types: Sequence[type[SemanticType]],
    output_type: type[SemanticType],
    sample_k: int = DEFAULT_SAMPLE_K,
) -> None:
    """Validate prepared data semantics against declared types.

    Args:
        data: Normalized internal dataset (DataSource).
        input_types: Declared semantic input types.
        output_type: Declared semantic output type (used to validate targets when supervised).
        sample_k: Max number of elements to sample for list-based validation.

    Raises:
        TypeError: If an obvious semantic mismatch is detected.
        ValueError: If configuration is invalid (e.g., sample_k <= 0).
    """

    if sample_k <= 0:
        raise ValueError(f"sample_k must be >= 1 (got {sample_k}).")

    input_types_tuple = tuple(input_types)
    n_inputs = len(input_types_tuple)
    if n_inputs <= 0:
        raise ValueError("input_types must not be empty.")

    input_names = input_column_names(n_inputs)
    for idx, expected in enumerate(input_types_tuple):
        name = input_names[idx]
        value = data.column(name)
        mismatch = expected.validate(value, sample_k=sample_k)
        if mismatch is not None:
            raise TypeError(
                "prepare(): input "
                f"'{name}' expected {expected!r}, but got { _format_observed(mismatch.observed) } "
                f"(at index {mismatch.index})."
            )

    if "target" in data.schema.fields:
        target_col = data.column("target")
        mismatch = output_type.validate(target_col, sample_k=sample_k)
        if mismatch is not None:
            raise TypeError(
                "prepare(): target expected "
                f"{output_type!r}, but got { _format_observed(mismatch.observed) } "
                f"(at index {mismatch.index})."
            )


def _format_observed(x: object) -> str:
    s = repr(x)
    if len(s) > 120:
        s = s[:117] + "..."
    return s
