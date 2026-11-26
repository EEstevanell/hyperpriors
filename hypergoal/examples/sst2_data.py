"""Local SST-2 benchmark dataset loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

SST2_DATASET_DESCRIPTION = (
    "Stanford Sentiment Treebank binary sentiment classification dataset "
    "(SST-2) in English. It consists of excerpts from movie reviews and is "
    "designed to study compositional effects of sentiment in language. The "
    "SST-2 setup is the binary version of the treebank, where negative and "
    "somewhat negative examples are mapped against somewhat positive and "
    "positive examples, with neutral examples discarded. The training data "
    "includes both complete sentences and the phrases parsed from them, while "
    "the development and test data contain complete sentences only."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
SST2_DATASET_DESCRIPTION_REDACTED = (
    "A binary sentiment classification dataset of short English texts drawn "
    "from movie reviews. Each text is labeled positive or negative; neutral "
    "texts are excluded. The training data includes both complete sentences "
    "and phrases taken from them, while the development and test data contain "
    "complete sentences only."
)

SST2_PROTOCOL_ID = "sst2-official-partitions-v1"

_SST2_COLUMNS = ("id", "sentence", "label")
_SST2_LABELS = {"0": "neg", "1": "pos"}


def _read_partition(path: Path, partition: str) -> tuple[list[str], list[str]]:
    """Read one `sst2/<partition>.csv` file, failing on any malformed row."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header = tuple(rows[0]) if rows else ()
    if header != _SST2_COLUMNS:
        raise ValueError(f"{path} must have columns {_SST2_COLUMNS}, got {header}.")

    texts: list[str] = []
    labels: list[str] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(_SST2_COLUMNS):
            raise ValueError(f"{path}:{line_number} has {len(row)} fields, expected 3.")
        row_id, raw_text, raw_label = row
        if not row_id.startswith(f"{partition}:") or row_id in seen_ids:
            raise ValueError(
                f"{path}:{line_number} id {row_id!r} must be unique and start with "
                f"{partition + ':'!r}."
            )
        seen_ids.add(row_id)
        text = raw_text.strip()
        if not text:
            raise ValueError(f"{path}:{line_number} has an empty sentence.")
        label = _SST2_LABELS.get(raw_label)
        if label is None:
            raise ValueError(f"{path}:{line_number} has label {raw_label!r}.")
        texts.append(text)
        labels.append(label)

    if set(labels) != set(_SST2_LABELS.values()):
        raise ValueError(f"{path} must contain both SST-2 classes, got {set(labels)}.")
    return texts, labels


def load_sst2_benchmark() -> TextClassificationBenchmarkDataset:
    """Load SST-2 with its official train / validation / test partitions.

    Candidates are fit on GLUE train and scored on GLUE dev during search; the
    labeled SST test sentences are used for the final evaluation only.
    """

    extracted_root = ensure_local_dataset_extracted("sst2") / "sst2"
    train_texts, train_labels = _read_partition(extracted_root / "train.csv", "train")
    validation_texts, validation_labels = _read_partition(
        extracted_root / "validation.csv", "validation"
    )
    test_texts, test_labels = _read_partition(extracted_root / "test.csv", "test")
    return TextClassificationBenchmarkDataset(
        search_texts=train_texts,
        search_labels=train_labels,
        official_test_texts=test_texts,
        official_test_labels=test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=True,
        validation_texts=validation_texts,
        validation_labels=validation_labels,
        validation_split_name="validation",
        protocol_id=SST2_PROTOCOL_ID,
    )
