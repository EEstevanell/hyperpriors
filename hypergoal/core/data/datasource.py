"""DataSource abstraction.

This module contains the HF datasets-backed concrete implementation (`ArrowDataSource`).
Protocol-only definitions live in `hypergoal/core/data/protocols.py` to keep imports lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import (
    Iterator,
    Mapping,
    Self,
    Sequence,
    overload,
)

from datasets import Dataset as HFDataset
from tqdm import tqdm

from hypergoal.core.data.schema import DataSchema
from hypergoal.core.data.protocols import coerce_row_mapping


@dataclass(frozen=True, slots=True)
class ArrowDataSource:
    """Thin wrapper around HF datasets.Dataset with HyperGOAL schema."""

    dataset: HFDataset
    schema: DataSchema

    def __post_init__(self) -> None:
        schema_cols = set(self.schema.fields)
        dataset_cols = set(self.dataset.column_names)
        if schema_cols != dataset_cols:
            missing_in_schema = ", ".join(sorted(dataset_cols - schema_cols))
            missing_in_dataset = ", ".join(sorted(schema_cols - dataset_cols))
            raise ValueError(
                "ArrowDataSource schema/dataset column mismatch. "
                f"Missing in schema: [{missing_in_schema}]. "
                f"Missing in dataset: [{missing_in_dataset}]."
            )

    @classmethod
    def from_xy(
        cls,
        X: Sequence[object],
        y: Sequence[object] | None,
        *,
        schema: DataSchema,
        input_col: str = "input",
        target_col: str = "target",
    ) -> Self:
        data: dict[str, list[object]] = {input_col: list(X)}
        if y is not None:
            data[target_col] = list(y)
        return cls(dataset=HFDataset.from_dict(data), schema=schema)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Sequence[object]],
        *,
        schema: DataSchema,
    ) -> Self:
        return cls(
            dataset=HFDataset.from_dict({k: list(v) for k, v in data.items()}),
            schema=schema,
        )

    def __len__(self) -> int:
        return self.dataset.num_rows

    @overload
    def __getitem__(self, idx: int) -> Mapping[str, object]: ...

    @overload
    def __getitem__(self, idx: slice) -> Self: ...

    def __getitem__(self, idx: int | slice) -> Mapping[str, object] | Self:
        if isinstance(idx, slice):
            return self.select(list(range(*idx.indices(len(self)))))
        return coerce_row_mapping(self.dataset[idx])

    def __iter__(self) -> Iterator[Mapping[str, object]]:
        for row in self.dataset:
            yield coerce_row_mapping(row)

    def select(self, indices: Sequence[int]) -> Self:
        return type(self)(dataset=self.dataset.select(indices), schema=self.schema)

    def column(self, name: str) -> Sequence[object]:
        self.schema.require(name)
        return self.dataset[name]

    @property
    def num_rows(self) -> int:
        return self.dataset.num_rows

    @property
    def column_names(self) -> list[str]:
        return list(self.dataset.column_names)

    @property
    def hf_dataset(self) -> HFDataset:
        """Escape hatch to the underlying HF Dataset."""

        return self.dataset

    def save(self, path: str | Path) -> None:
        """Persist the underlying dataset to disk."""

        # HF datasets uses tqdm for progress reporting, which defaults to a multiprocessing-aware
        # lock. In process-isolated/TTY-heavy contexts this can fail when spawning the
        # `multiprocessing.resource_tracker`. A thread lock is sufficient for our usage here and
        # avoids the extra subprocess.
        try:
            tqdm.set_lock(threading.RLock())
        except Exception:
            # Best effort: saving data must not be blocked by progress-bar lock setup.
            pass

        self.dataset.save_to_disk(str(path))

    @classmethod
    def load(cls, path: str | Path, *, schema: DataSchema) -> Self:
        """Load an ArrowDataSource from a dataset saved via HF datasets."""

        return cls(dataset=HFDataset.load_from_disk(str(path)), schema=schema)


class InMemoryDataSource(ArrowDataSource):
    """Convenience alias for ArrowDataSource constructed from in-memory data."""
