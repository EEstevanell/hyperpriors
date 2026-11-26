"""Data abstractions.

Implements the DataSource + DataSchema contracts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hypergoal.core.data.protocols import DataSource
from hypergoal.core.data.ref import ArrowDataSourceRef, DataSourceRef
from hypergoal.core.data.schema import DataSchema, FieldSpec

if TYPE_CHECKING:  # pragma: no cover
    from hypergoal.core.data.datasource import ArrowDataSource, InMemoryDataSource
else:
    try:
        from hypergoal.core.data.datasource import ArrowDataSource, InMemoryDataSource
    except Exception:  # pragma: no cover
        # Optional backend (HF datasets) may be unavailable in minimal environments.
        ArrowDataSource = None  # type: ignore[assignment]
        InMemoryDataSource = None  # type: ignore[assignment]

__all__ = [
    "FieldSpec",
    "DataSchema",
    "DataSource",
    "ArrowDataSource",
    "InMemoryDataSource",
    "DataSourceRef",
    "ArrowDataSourceRef",
]
