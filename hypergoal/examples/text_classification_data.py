"""Shared benchmark dataclasses for local text-classification experiment families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hypergoal.runtime.evaluation.stratification import StratifyMode


@dataclass(frozen=True, slots=True)
class TextClassificationBenchmarkDataset:
    """Benchmark-ready search and held-out splits for one text-classification task.

    When `validation_texts`/`validation_labels` are set, the dataset supplies a
    predefined validation partition: search candidates are fit on the search
    rows only and scored on the validation rows only, instead of on a random
    holdout carved out of the search rows (see `resolve_search_partition`).
    """

    search_texts: list[str]
    search_labels: list[str]
    official_test_texts: list[str]
    official_test_labels: list[str]
    train_split_names: tuple[str, ...]
    test_split_name: str
    train_includes_eval_split: bool
    validation_texts: list[str] | None = None
    validation_labels: list[str] | None = None
    validation_split_name: str | None = None
    protocol_id: str | None = None


class SupportsSearchPartition(Protocol):
    """Benchmark splits that may carry a predefined validation partition."""

    @property
    def search_texts(self) -> list[str]: ...

    @property
    def search_labels(self) -> list[str]: ...

    @property
    def validation_texts(self) -> list[str] | None: ...

    @property
    def validation_labels(self) -> list[str] | None: ...

    @property
    def validation_split_name(self) -> str | None: ...

    @property
    def protocol_id(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class SearchPartition:
    """Rows handed to `AutoML.fit` and to the final official-test refit.

    `validation_start` is `None` for datasets without a predefined validation
    partition (the evaluator then draws its usual random holdout). Otherwise
    rows `[0, validation_start)` are training rows and rows
    `[validation_start, len(texts))` are the predefined validation rows.
    """

    texts: list[str]
    labels: list[str]
    validation_start: int | None


def resolve_search_partition(dataset: SupportsSearchPartition) -> SearchPartition:
    """Return the search rows, appending the predefined validation rows if any."""

    validation_texts = dataset.validation_texts
    validation_labels = dataset.validation_labels
    if (validation_texts is None) != (validation_labels is None):
        raise ValueError(
            "validation_texts and validation_labels must be provided together."
        )
    if len(dataset.search_texts) != len(dataset.search_labels):
        raise ValueError("search_texts and search_labels must have the same length.")
    if validation_texts is None or validation_labels is None:
        return SearchPartition(
            texts=list(dataset.search_texts),
            labels=list(dataset.search_labels),
            validation_start=None,
        )
    if len(validation_texts) != len(validation_labels):
        raise ValueError(
            "validation_texts and validation_labels must have the same length."
        )
    if not dataset.search_texts or not validation_texts:
        raise ValueError(
            "A predefined validation partition needs non-empty search and "
            "validation rows."
        )
    return SearchPartition(
        texts=[*dataset.search_texts, *validation_texts],
        labels=[*dataset.search_labels, *validation_labels],
        validation_start=len(dataset.search_texts),
    )


def holdout_split_args(
    partition: SearchPartition,
    *,
    test_size: float | None,
    stratify: StratifyMode | None,
) -> tuple[float | None, StratifyMode | None]:
    """Return the random-holdout `(test_size, stratify)` to use for `partition`.

    A predefined validation partition fixes the holdout split, so both are `None`.
    """

    if partition.validation_start is not None:
        return None, None
    return test_size, stratify


def validation_partition_protocol(
    dataset: SupportsSearchPartition,
) -> dict[str, object]:
    """Return the `dataset_protocol` keys describing a predefined validation partition.

    Datasets without one get an empty dict, so their protocol payloads are unchanged.
    """

    if dataset.validation_texts is None:
        return {}
    if dataset.protocol_id is None or dataset.validation_split_name is None:
        raise ValueError(
            "A dataset with a predefined validation partition must set "
            "protocol_id and validation_split_name."
        )
    return {
        "protocol_id": dataset.protocol_id,
        "validation_split_name": dataset.validation_split_name,
        "validation_samples": len(dataset.validation_texts),
    }
