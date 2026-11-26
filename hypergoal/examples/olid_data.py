"""Local OLID benchmark dataset loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

OLID_DATASET_DESCRIPTION = (
    "OLID Subtask A is an English offensive language identification benchmark over "
    "tweets. Each tweet is labeled as either offensive or not offensive, and the "
    "benchmark uses the original train split together with the official test set "
    "and gold labels from OffensEval 2019."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
OLID_DATASET_DESCRIPTION_REDACTED = (
    "A binary English offensive-language detection dataset of short social-media "
    "posts. Each post is labeled offensive or not offensive, and non-offensive "
    "posts are the majority class."
)

_OLID_LABELS = frozenset({"offensive", "not_offensive"})


def _read_rows(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != ("text", "label"):
            raise ValueError(
                f"OLID CSV must have columns ('text', 'label'), got {fieldnames}."
            )
        for row in reader:
            text = str(row["text"]).strip()
            label = str(row["label"]).strip()
            if not text:
                continue
            if label not in _OLID_LABELS:
                raise ValueError(f"Unsupported OLID label value: {label!r}.")
            texts.append(text)
            labels.append(label)
    return texts, labels


def load_olid_benchmark() -> TextClassificationBenchmarkDataset:
    """Load OLID with search on train and official test on test."""

    extracted_root = ensure_local_dataset_extracted("olid")
    search_texts, search_labels = _read_rows(extracted_root / "train.csv")
    official_test_texts, official_test_labels = _read_rows(extracted_root / "test.csv")
    if not search_texts or not official_test_texts:
        raise ValueError("OLID loader returned an empty split.")
    return TextClassificationBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )
