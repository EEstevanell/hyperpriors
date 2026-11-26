"""Local TREC-6 benchmark dataset loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

TREC6_DATASET_DESCRIPTION = (
    "TREC-6 is an English question classification benchmark with six coarse answer "
    "types: abbreviation, description, entity, human, location, and numeric. The "
    "examples are short natural-language questions and the benchmark uses the "
    "canonical train/test split introduced for question classification research."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
TREC6_DATASET_DESCRIPTION_REDACTED = (
    "An English question classification dataset of short natural-language "
    "questions. Each question is labeled with one of six coarse categories for "
    "the kind of answer it expects: a person, a place, a quantity or date, an "
    "object or other named thing, a definition or explanation, or the expansion "
    "of an acronym. The acronym category is rare."
)

_TREC6_LABELS = frozenset(
    {
        "abbreviation",
        "description",
        "entity",
        "human",
        "location",
        "numeric",
    }
)


def _read_rows(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != ("text", "label"):
            raise ValueError(
                f"TREC-6 CSV must have columns ('text', 'label'), got {fieldnames}."
            )
        for row in reader:
            text = str(row["text"]).strip()
            label = str(row["label"]).strip()
            if not text:
                continue
            if label not in _TREC6_LABELS:
                raise ValueError(f"Unsupported TREC-6 label value: {label!r}.")
            texts.append(text)
            labels.append(label)
    return texts, labels


def load_trec6_benchmark() -> TextClassificationBenchmarkDataset:
    """Load TREC-6 with search on train and official test on test."""

    extracted_root = ensure_local_dataset_extracted("trec6")
    search_texts, search_labels = _read_rows(extracted_root / "train.csv")
    official_test_texts, official_test_labels = _read_rows(extracted_root / "test.csv")
    if not search_texts or not official_test_texts:
        raise ValueError("TREC-6 loader returned an empty split.")
    return TextClassificationBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )
