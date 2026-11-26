"""Local Twenty Newsgroups benchmark loader backed by the checked-in zip archive."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

from .local_zip_datasets import ensure_local_dataset_extracted
from .text_classification_data import TextClassificationBenchmarkDataset

TWENTY_NEWSGROUPS_DATASET_DESCRIPTION = (
    "Twenty Newsgroups is a 20-class English document classification benchmark over "
    "Usenet posts. This local benchmark archive preserves the canonical train/test "
    "split cardinality after removing headers, footers, and quoted reply blocks to "
    "reduce metadata leakage."
)

# De-identified paraphrase used by the `hierarchical-redacted` arm:
# benchmark name, source, and identifying statistics removed; task type,
# language, domain, and class structure preserved.
TWENTY_NEWSGROUPS_DATASET_DESCRIPTION_REDACTED = (
    "An English topic classification dataset of discussion-forum posts spanning "
    "twenty topic categories, such as computing, science, politics, religion, "
    "sports, and hobbies, several of which are closely related. Message headers, "
    "footers, and quoted replies are removed, so each example is the body text "
    "of a post. Classes are roughly balanced."
)

csv.field_size_limit(sys.maxsize)

_TWENTY_NEWSGROUPS_LABELS = frozenset(
    {
        "alt.atheism",
        "comp.graphics",
        "comp.os.ms-windows.misc",
        "comp.sys.ibm.pc.hardware",
        "comp.sys.mac.hardware",
        "comp.windows.x",
        "misc.forsale",
        "rec.autos",
        "rec.motorcycles",
        "rec.sport.baseball",
        "rec.sport.hockey",
        "sci.crypt",
        "sci.electronics",
        "sci.med",
        "sci.space",
        "soc.religion.christian",
        "talk.politics.guns",
        "talk.politics.mideast",
        "talk.politics.misc",
        "talk.religion.misc",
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
                "Twenty Newsgroups CSV must have columns ('text', 'label'), got "
                f"{fieldnames}."
            )
        for row in reader:
            text = str(row["text"]).strip()
            label = str(row["label"]).strip()
            if label not in _TWENTY_NEWSGROUPS_LABELS:
                raise ValueError(
                    f"Unsupported Twenty Newsgroups label value: {label!r}."
                )
            texts.append(text)
            labels.append(label)
    return texts, labels


def load_twenty_newsgroups_benchmark() -> TextClassificationBenchmarkDataset:
    """Load Twenty Newsgroups with search on train and official test on test."""

    extracted_root = ensure_local_dataset_extracted("twenty_newsgroups")
    search_texts, search_labels = _read_rows(extracted_root / "train.csv")
    official_test_texts, official_test_labels = _read_rows(extracted_root / "test.csv")
    if not search_texts or not official_test_texts:
        raise ValueError("Twenty Newsgroups loader returned an empty split.")
    return TextClassificationBenchmarkDataset(
        search_texts=search_texts,
        search_labels=search_labels,
        official_test_texts=official_test_texts,
        official_test_labels=official_test_labels,
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )
