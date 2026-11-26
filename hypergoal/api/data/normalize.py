"""User-facing data adapters and normalization.

This module parses `AutoML.prepare(...)` inputs (and `fit(...)` convenience inputs) and
normalizes supported user containers into:
- `ArrowDataSource` (HF datasets backend)
- an auto-generated `DataSchema` derived from declared semantic types
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from datasets import Dataset as HFDataset

from hypergoal.api.data.adapters.columns import coerce_column
from hypergoal.api.data.adapters.hf import coerce_dataset_like, load_dataset
from hypergoal.api.data.names import input_column_names
from hypergoal.core.data import ArrowDataSource, DataSchema, FieldSpec
from hypergoal.core.typesystem.base import SemanticType
from hypergoal.types import Target


@dataclass(frozen=True, slots=True)
class ColumnFitData:
    inputs: tuple[object, ...]
    y: object | None


@dataclass(frozen=True, slots=True)
class DatasetFitData:
    dataset: HFDataset | Path


ParsedFitData: TypeAlias = ColumnFitData | DatasetFitData


def parse_fit_data(
    *,
    inputs: tuple[object, ...],
    X: object | tuple[object, ...] | None,
    y: object | None,
    n_inputs: int,
) -> ParsedFitData:
    """Parse `AutoML.prepare` user inputs into a canonical representation.

    Rules:
    - If `X` is provided, no positional inputs are allowed.
    - Dataset mode:
      - `prepare(dataset, ...)` where dataset is `datasets.Dataset` or an on-disk dataset
        `Path/str`.
      - `prepare(X=dataset, ...)` with the same accepted types.
      - In dataset mode, `y` must be omitted; include a `"target"` column instead.
    - Column mode:
      - Positional: `prepare(X1, ..., objectives=[...])` or
        `prepare(X1, ..., y, objectives=[...])`
        (final positional argument is `y` when present).
      - Keyword: `prepare(X=X, y=y, ...)` or `prepare(X=(X1, X2, ...), y=y, ...)`.
    """

    if n_inputs <= 0:
        raise ValueError(f"n_inputs must be >= 1 (got {n_inputs}).")

    if X is not None and inputs:
        raise ValueError("Do not pass positional inputs together with keyword X=.")

    dataset_from_X = coerce_dataset_like(X) if X is not None else None
    if dataset_from_X is not None:
        if y is not None:
            raise ValueError(
                "When passing a datasets.Dataset or dataset path via X=, do not pass y=. "
                "Include a 'target' column in the dataset instead."
            )
        return DatasetFitData(dataset=dataset_from_X)

    if len(inputs) == 1:
        dataset_from_pos = coerce_dataset_like(inputs[0])
        if dataset_from_pos is not None:
            if y is not None:
                raise ValueError(
                    "When passing a datasets.Dataset or dataset path positionally, "
                    "do not pass y=. Include a 'target' column in the dataset instead."
                )
            return DatasetFitData(dataset=dataset_from_pos)

    parsed_inputs: tuple[object, ...]
    y_positional: object | None = None

    if X is not None:
        parsed_inputs = _parse_X_tuple(X, n_inputs=n_inputs)
    else:
        parsed_inputs, y_positional = _parse_positional_inputs(
            inputs, n_inputs=n_inputs
        )

    if y_positional is not None and y is not None:
        raise ValueError("Do not pass both a positional y and keyword y=.")

    return ColumnFitData(inputs=parsed_inputs, y=y if y is not None else y_positional)


def to_arrow_datasource(
    parsed: ParsedFitData,
    *,
    input_types: Sequence[type[SemanticType]],
    output_type: type[SemanticType],
) -> ArrowDataSource:
    """Normalize parsed fit data into an ArrowDataSource with auto schema."""

    input_types_tuple = tuple(input_types)
    if len(input_types_tuple) == 0:
        raise ValueError("input_types must not be empty.")

    if not issubclass(output_type, SemanticType):
        raise TypeError(
            f"output_type must be a SemanticType subclass (got {output_type!r})."
        )

    if isinstance(parsed, DatasetFitData):
        dataset = load_dataset(parsed.dataset)
        return _from_hf_dataset(
            dataset,
            input_types=input_types_tuple,
            output_type=output_type,
        )

    inputs = parsed.inputs
    if len(inputs) != len(input_types_tuple):
        raise ValueError(
            "Parsed inputs length mismatch: expected "
            f"{len(input_types_tuple)} but got {len(inputs)}."
        )

    input_names = input_column_names(len(input_types_tuple))

    input_columns: dict[str, list[object]] = {}
    for idx, (name, raw) in enumerate(zip(input_names, inputs, strict=True)):
        input_columns[name] = coerce_column(raw, label=f"X[{idx}]")

    y_values: list[object] | None = None
    if parsed.y is not None:
        y_values = coerce_column(parsed.y, label="y")

    _validate_aligned_lengths(input_columns, y_values)

    schema = _auto_schema(
        input_types=input_types_tuple,
        output_type=output_type,
        supervised=y_values is not None,
    )

    data: dict[str, Sequence[object]] = dict(input_columns)
    if y_values is not None:
        data["target"] = y_values

    return ArrowDataSource.from_dict(data, schema=schema)


def _from_hf_dataset(
    dataset: HFDataset,
    *,
    input_types: tuple[type[SemanticType], ...],
    output_type: type[SemanticType],
) -> ArrowDataSource:
    input_names = input_column_names(len(input_types))
    has_target = "target" in dataset.column_names
    expected = set(input_names) | ({"target"} if has_target else set())
    observed = set(dataset.column_names)

    if observed != expected:
        missing = ", ".join(sorted(expected - observed))
        extra = ", ".join(sorted(observed - expected))
        raise ValueError(
            "datasets.Dataset columns do not match the expected canonical schema. "
            f"Expected: [{', '.join(sorted(expected))}]. "
            f"Missing: [{missing}]. "
            f"Extra: [{extra}]."
        )

    if dataset.num_rows <= 0:
        raise ValueError("Empty datasets are not supported (num_rows == 0).")

    schema = _auto_schema(
        input_types=input_types,
        output_type=output_type,
        supervised=has_target,
    )
    return ArrowDataSource(dataset=dataset, schema=schema)


def _auto_schema(
    *,
    input_types: tuple[type[SemanticType], ...],
    output_type: type[SemanticType],
    supervised: bool,
) -> DataSchema:
    fields: dict[str, FieldSpec] = {}
    for name, t in zip(input_column_names(len(input_types)), input_types, strict=True):
        if not issubclass(t, SemanticType):
            raise TypeError(
                f"input_types must contain SemanticType subclasses (got {t!r})."
            )
        fields[name] = FieldSpec(name=name, semantic_type=t)

    if supervised:
        fields["target"] = FieldSpec(name="target", semantic_type=Target[output_type])

    return DataSchema(fields=fields)


def _parse_X_tuple(
    X: object | tuple[object, ...], *, n_inputs: int
) -> tuple[object, ...]:
    if n_inputs == 1:
        if isinstance(X, tuple):
            if len(X) != 1:
                raise ValueError(
                    f"For n_inputs=1, X must be a single object or a 1-tuple (got len(X)={len(X)})."
                )
            return (X[0],)
        return (X,)

    if not isinstance(X, tuple):
        raise ValueError(
            "For multi-input tasks, X must be a tuple (X=(X0, X1, ...)) "
            f"with length {n_inputs}."
        )
    if len(X) != n_inputs:
        raise ValueError(f"Expected X to have length {n_inputs}, but got {len(X)}.")
    return X


def _parse_positional_inputs(
    inputs: tuple[object, ...], *, n_inputs: int
) -> tuple[tuple[object, ...], object | None]:
    if len(inputs) < n_inputs:
        raise ValueError(
            f"Expected at least {n_inputs} positional inputs, but got {len(inputs)}."
        )

    if len(inputs) == n_inputs:
        return inputs, None

    if len(inputs) == n_inputs + 1:
        return inputs[:-1], inputs[-1]

    raise ValueError(
        "Too many positional arguments. Expected either "
        f"{n_inputs} inputs (unsupervised) or {n_inputs + 1} args (supervised: inputs + y), "
        f"but got {len(inputs)}."
    )


def _validate_aligned_lengths(
    inputs: dict[str, list[object]],
    y: list[object] | None,
) -> None:
    lengths: dict[str, int] = {k: len(v) for k, v in inputs.items()}
    if y is not None:
        lengths["target"] = len(y)

    unique = set(lengths.values())
    if len(unique) > 1:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(lengths.items()))
        raise ValueError(f"Input length mismatch: {parts}.")

    n = next(iter(unique)) if unique else 0
    if n <= 0:
        raise ValueError("Empty datasets are not supported (num_rows == 0).")
