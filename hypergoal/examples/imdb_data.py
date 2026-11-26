"""Data-loading helpers for IMDb benchmark examples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

IMDB_SENTIMENT_DATASET_DESCRIPTION = (
    "IMDb Large Movie Review Dataset for binary sentiment classification in English. "
    "50,000 labeled full-length movie reviews (25,000 train + 25,000 test), balanced "
    "across classes (`pos`=25,000, `neg`=25,000). Domain is user-written film-review "
    "text with varied length, tone, and lexical style. Task objective is robust sentiment "
    "polarity generalization under noisy natural language."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED = (
    "A binary sentiment classification dataset of full-length, user-written movie "
    "reviews in English. Reviews vary in length, tone, and lexical style, and the "
    "two sentiment classes are balanced. Task objective is robust sentiment "
    "polarity generalization under noisy natural language."
)


@dataclass(frozen=True, slots=True)
class IMDbBenchmarkDataset:
    """Benchmark-ready IMDb splits for search and final official-test evaluation."""

    search_texts: list[str]
    search_labels: list[str]
    official_test_texts: list[str]
    official_test_labels: list[str]
    train_split_names: tuple[str, ...]
    test_split_name: str
    train_includes_eval_split: bool
    # IMDb never ships a predefined validation partition; these mirror the
    # optional fields of `TextClassificationBenchmarkDataset` so the shared
    # search runtime can treat both dataset types uniformly.
    validation_texts: list[str] | None = None
    validation_labels: list[str] | None = None
    validation_split_name: str | None = None
    protocol_id: str | None = None


def _normalize_imdb_label(value: object) -> str:
    raw = int(value)
    if raw == 0:
        return "neg"
    if raw == 1:
        return "pos"
    raise ValueError(f"Unsupported IMDb label value: {value!r}")


def _dataset_split_names(dataset: object) -> tuple[str, ...]:
    keys: Callable[[], object] | None = getattr(dataset, "keys", None)
    if not callable(keys):
        raise TypeError("IMDb dataset payload does not expose split keys().")
    raw_names = keys()
    try:
        return tuple(str(name) for name in raw_names)
    except TypeError as exc:
        raise TypeError("IMDb dataset split keys are not iterable.") from exc


def _extract_split(
    dataset: object,
    *,
    split_name: str,
) -> tuple[list[str], list[str]]:
    try:
        split = dataset[split_name]  # type: ignore[index]
    except Exception as exc:
        raise ValueError(f"IMDb dataset is missing split {split_name!r}.") from exc
    try:
        raw_texts = list(split["text"])  # type: ignore[index]
        raw_labels = list(split["label"])  # type: ignore[index]
    except Exception as exc:
        raise ValueError(
            f"IMDb split {split_name!r} must contain 'text' and 'label' columns."
        ) from exc
    if len(raw_texts) != len(raw_labels):
        raise ValueError(
            "IMDb split has mismatched column lengths "
            f"for split {split_name!r}: text={len(raw_texts)}, label={len(raw_labels)}."
        )
    texts = [str(value) for value in raw_texts]
    labels = [_normalize_imdb_label(value) for value in raw_labels]
    return texts, labels


def _collect_splits(
    dataset: object,
    *,
    split_names: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for split_name in split_names:
        split_texts, split_labels = _extract_split(dataset, split_name=split_name)
        texts.extend(split_texts)
        labels.extend(split_labels)
    return texts, labels


def _resolve_eval_split_name(available_splits: tuple[str, ...]) -> str | None:
    for split_name in ("validation", "eval", "dev"):
        if split_name in available_splits:
            return split_name
    return None


def load_imdb_full(
    *,
    include_eval_in_train: bool = True,
) -> IMDbBenchmarkDataset:
    """Load IMDb with benchmark-clean split handling.

    Search and model selection run on the training partition only. Official test remains
    withheld and is used only for final post-search reporting.

    Notes:
        This loader preserves the dataset order provided by the upstream `datasets` package.
        It does not shuffle or subsample any split.
    """

    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover - exercised in runtime environments
        raise RuntimeError(
            "IMDb example requires the `datasets` package (huggingface-datasets)."
        ) from exc

    dataset = load_dataset("stanfordnlp/imdb")
    split_names = _dataset_split_names(dataset)
    if "train" not in split_names:
        raise ValueError("IMDb dataset must expose a 'train' split.")
    if "test" not in split_names:
        raise ValueError("IMDb dataset must expose a 'test' split.")

    train_split_names: tuple[str, ...] = ("train",)
    train_includes_eval_split = False
    if include_eval_in_train:
        eval_split_name = _resolve_eval_split_name(split_names)
        if eval_split_name is not None:
            train_split_names = ("train", eval_split_name)
            train_includes_eval_split = True

    search_texts, search_labels = _collect_splits(
        dataset,
        split_names=train_split_names,
    )
    official_test_texts, official_test_labels = _collect_splits(
        dataset,
        split_names=("test",),
    )
    if not search_texts:
        raise ValueError("IMDb dataset load returned zero training samples.")
    if not official_test_texts:
        raise ValueError("IMDb dataset load returned zero official test samples.")

    return IMDbBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=train_split_names,
        test_split_name="test",
        train_includes_eval_split=train_includes_eval_split,
    )
