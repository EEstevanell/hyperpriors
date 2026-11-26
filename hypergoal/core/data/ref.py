"""Disk-backed DataSource references for process isolation.

Under multiprocessing spawn, passing large/live dataset objects across the process boundary is
often brittle. This module defines a small, serializable reference type that can be loaded in the
worker process.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

from hypergoal.core.data.protocols import DataSource
from hypergoal.core.data.schema import DataSchema


@runtime_checkable
class DataSourceRef(Protocol):
    """Serializable reference that can be loaded into a concrete DataSource."""

    def load(self) -> DataSource: ...


@dataclass(frozen=True, slots=True)
class ArrowDataSourceRef:
    """Reference to an ArrowDataSource persisted via HF datasets `save_to_disk`."""

    path: Path
    schema: DataSchema
    num_rows: int

    def load(self) -> DataSource:
        # Lazy import: avoid importing the HF datasets backend at module import time.
        from hypergoal.core.data.datasource import ArrowDataSource

        return cast(DataSource, ArrowDataSource.load(self.path, schema=self.schema))
