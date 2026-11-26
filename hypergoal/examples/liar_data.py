"""Local LIAR benchmark dataset loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

LIAR_DATASET_DESCRIPTION = (
    "LIAR is a six-way fact-checking dataset of short English political "
    "statements collected from PolitiFact. Each statement is labeled for "
    "truthfulness as `pants-fire`, `false`, `barely-true`, `half-true`, "
    "`mostly-true`, or `true`, and the original dataset also includes "
    "metadata such as subject, speaker, party, job title, state, context, "
    "and speaker credit history."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and fingerprint label vocabulary removed; task type,
# language, domain, and class structure preserved.
LIAR_DATASET_DESCRIPTION_REDACTED = (
    "A six-way veracity classification dataset of short English political "
    "statements sourced from a fact-checking service. Each statement is labeled on "
    "an ordinal truthfulness scale ranging from entirely false to entirely true."
)


def _read_rows(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_columns = (
            "ID",
            "label",
            "statement",
            "subjects",
            "speaker",
            "speaker_job_title",
            "state_info",
            "party_affiliation",
            "barely_true_counts",
            "false_counts",
            "half_true_counts",
            "mostly_true_counts",
            "pants_on_fire_counts",
            "context",
        )
        if tuple(reader.fieldnames or ()) != expected_columns:
            raise ValueError(
                "LIAR CSV columns do not match the checked-in archive schema."
            )
        for row in reader:
            statement = str(row["statement"]).strip()
            label = str(row["label"]).strip()
            if not statement:
                continue
            if not label:
                raise ValueError("LIAR row is missing a label.")
            texts.append(statement)
            labels.append(label)
    return texts, labels


def load_liar_benchmark() -> TextClassificationBenchmarkDataset:
    """Load LIAR with search on train and official test on test."""

    extracted_root = ensure_local_dataset_extracted("liar")
    dataset_root = extracted_root / "liar"
    search_texts, search_labels = _read_rows(dataset_root / "train.csv")
    official_test_texts, official_test_labels = _read_rows(dataset_root / "test.csv")
    if not search_texts or not official_test_texts:
        raise ValueError("LIAR loader returned an empty split.")
    return TextClassificationBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )
