"""Column-like adapters.

These helpers normalize common python containers into `list[object]` columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, cast
from types import ModuleType

from hypergoal.api.data.adapters.hf import coerce_dataset_like
from hypergoal.api.data.adapters.lists import is_list_like, to_list


class _NumpyArrayLike(Protocol):
    ndim: int

    def tolist(self) -> object: ...


class _PandasDataFrameLike(Protocol):
    def to_numpy(self) -> _NumpyArrayLike: ...


class _PandasSeriesLike(Protocol):
    def tolist(self) -> object: ...


def coerce_column(values: object, *, label: str) -> list[object]:
    """Normalize a user-provided column to a `list[object]`."""

    dataset_like = coerce_dataset_like(values)
    if dataset_like is not None:
        raise TypeError(
            f"{label} was a datasets.Dataset or dataset path. "
            "Pass the dataset as X=... (dataset mode) instead of as a column."
        )

    if isinstance(values, (str, bytes)):
        raise TypeError(
            f"{label} must be a sequence of samples, not a {type(values).__name__!r}. "
            "If you meant a single sample, wrap it in a list."
        )

    np = _try_import_numpy()
    ndarray = getattr(np, "ndarray", None) if np is not None else None
    if isinstance(ndarray, type) and isinstance(values, ndarray):
        array_values = cast(_NumpyArrayLike, values)
        if array_values.ndim == 0:
            raise TypeError(f"{label} must be array-like with ndim >= 1 (got ndim=0).")
        return list(cast(Sequence[object], array_values.tolist()))

    pd = _try_import_pandas()
    dataframe = getattr(pd, "DataFrame", None) if pd is not None else None
    series = getattr(pd, "Series", None) if pd is not None else None
    if isinstance(dataframe, type) and isinstance(values, dataframe):
        frame_values = cast(_PandasDataFrameLike, values)
        return list(cast(Sequence[object], frame_values.to_numpy().tolist()))
    if isinstance(series, type) and isinstance(values, series):
        series_values = cast(_PandasSeriesLike, values)
        return list(cast(Sequence[object], series_values.tolist()))

    if is_list_like(values):
        return to_list(cast(Sequence[object], values))

    raise TypeError(
        f"{label} must be a sequence (e.g., list/tuple), numpy.ndarray, or pandas object; "
        f"got {type(values)!r}."
    )


def _try_import_numpy() -> ModuleType | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover
        return None
    return np


def _try_import_pandas() -> ModuleType | None:
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover
        return None
    return pd
