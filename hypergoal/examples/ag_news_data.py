"""Local AG News benchmark dataset loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

AG_NEWS_DATASET_DESCRIPTION = (
    "AG News is an English news topic classification dataset constructed from "
    "news articles gathered from more than 2,000 sources. The benchmark uses "
    "the four largest topic classes, `world`, `sports`, `business`, and "
    "`science_technology`, and each example is represented as short news text "
    "formed from a title and description."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
AG_NEWS_DATASET_DESCRIPTION_REDACTED = (
    "An English news topic classification dataset with four topic classes covering "
    "international affairs, sports, business, and science/technology. Each example "
    "is a short news text formed from a headline and a brief description, with "
    "classes evenly represented."
)

_AG_NEWS_LABELS = {
    "0": "world",
    "1": "sports",
    "2": "business",
    "3": "science_technology",
}


def _read_rows(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != ("text", "label"):
            raise ValueError(
                f"AG News CSV must have columns ('text', 'label'), got {fieldnames}."
            )
        for row in reader:
            raw_text = str(row["text"]).strip()
            raw_label = str(row["label"]).strip()
            if not raw_text:
                continue
            label = _AG_NEWS_LABELS.get(raw_label)
            if label is None:
                raise ValueError(f"Unsupported AG News label value: {raw_label!r}.")
            texts.append(raw_text)
            labels.append(label)
    return texts, labels


def load_ag_news_benchmark() -> TextClassificationBenchmarkDataset:
    """Load AG News with search on train and official test on test."""

    extracted_root = ensure_local_dataset_extracted("ag_news")
    search_texts, search_labels = _read_rows(extracted_root / "train.csv")
    official_test_texts, official_test_labels = _read_rows(extracted_root / "test.csv")
    if not search_texts or not official_test_texts:
        raise ValueError("AG News loader returned an empty split.")
    return TextClassificationBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )
