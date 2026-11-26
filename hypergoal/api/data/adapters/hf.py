"""HuggingFace datasets adapters."""

from __future__ import annotations

from pathlib import Path

from datasets import Dataset as HFDataset


def coerce_dataset_like(value: object) -> HFDataset | Path | None:
    """Return dataset-like inputs supported by `fit()` dataset mode.

    Supported:
    - `datasets.Dataset`
    - `Path`
    - `str` that points to an existing path
    """

    if value is None:
        return None

    if isinstance(value, HFDataset):
        return value

    if isinstance(value, Path):
        return value

    if isinstance(value, str):
        path = Path(value)
        if path.exists():
            return path

    return None


def load_dataset(dataset: HFDataset | Path) -> HFDataset:
    """Load a dataset from disk if needed."""

    if isinstance(dataset, Path):
        if not dataset.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {dataset}")
        return HFDataset.load_from_disk(str(dataset))
    return dataset
