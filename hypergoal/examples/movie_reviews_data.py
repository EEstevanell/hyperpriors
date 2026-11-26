"""Shared utilities for movie-reviews examples.

Intent: keep runnable examples very small by centralizing:
- downloading/loading legacy AutoGOAL/XAutoLM `movie_reviews` dataset
- deterministic splits
- sentiment prompt/label helpers
- an importable metric usable by evaluation workers

Note: we intentionally avoid importing the legacy `autogoal` Python package just
to download data, so examples don't inherit legacy dependency constraints.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence, cast

from hypergoal.config.paths import resolve_hypergoal_home
from hypergoal.metrics.decorator import metric
from hypergoal.types import GeneratedText, Seq, Target

SENTIMENT_POSITIVE = "positive"
SENTIMENT_NEGATIVE = "negative"
MOVIE_REVIEWS_DATASET_DESCRIPTION = (
    "NLTK movie_reviews corpus for binary sentiment classification in English movie "
    "reviews. 2,000 labeled documents with balanced classes (`pos`=1,000, `neg`=1,000) "
    "from the film-review domain. Reviews are generally shorter and more curated than "
    "IMDb full reviews. Example runs may use deterministic subsets via `max_examples`; "
    "holdout splits remain stratified to preserve class coverage."
)


def _default_workspace_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists() and (candidate / "hypergoal").exists():
        return candidate
    return Path.cwd()


def hypergoal_home() -> Path:
    """Return the writable HyperGOAL workspace root (`.../.hypergoal`)."""
    return resolve_hypergoal_home(start_path=_default_workspace_root())


def env_bool(name: str, *, default: bool) -> bool:
    """Parse a boolean environment variable with strict accepted values."""

    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{name} must be one of 1/0,true/false,yes/no,on/off (got {raw!r})."
    )


def find_worker_log_artifacts(artifacts_root: Path) -> list[str]:
    """Return relative paths of captured worker stdout/stderr log files."""

    if not artifacts_root.exists():
        return []
    paths = sorted(artifacts_root.rglob("worker.*.log"))
    return [str(path.relative_to(artifacts_root)) for path in paths]


def configure_example_runtime() -> None:
    """Set conservative defaults so examples keep console output focused."""

    # Examples are intended to be stable and low-overhead by default.
    # Search observability defaults are passed directly in each example script.
    #
    # NOTE: In sandboxed environments, default HF caches (e.g., `~/.cache/huggingface`) may be
    # read-only. Pin them under the HyperGOAL workspace so examples remain runnable.
    hf_cache_root = hypergoal_home() / "cache" / "huggingface"
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HOME", str(hf_cache_root))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_cache_root / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_cache_root / "transformers"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        from datasets.utils.logging import disable_progress_bar
    except Exception:
        return

    try:
        disable_progress_bar()
    except Exception:
        # Best effort only: examples should not fail due to logging controls.
        pass


def ensure_movie_reviews_downloaded() -> Path:
    """Ensure legacy `movie_reviews` exists and return its directory.

    This uses the legacy dataset registry (same source as XAutoLM), but stores
    under the local HyperGOAL workspace:
    - `.hypergoal/data/movie_reviews`
    """

    root = hypergoal_home() / "data"
    dataset_dir = root / "movie_reviews"
    dataset_zip = root / "movie_reviews.zip"

    sample_files = list(dataset_dir.rglob("*.txt")) if dataset_dir.exists() else []
    if sample_files:
        return dataset_dir

    root.mkdir(parents=True, exist_ok=True)

    # Source used by the legacy AutoGOAL dataset registry for `movie_reviews`.
    url = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip"

    if not dataset_zip.exists():
        try:
            with urllib.request.urlopen(url) as response, dataset_zip.open("wb") as fp:
                fp.write(response.read())
        except Exception as exc:
            raise RuntimeError(
                "Failed to download movie_reviews.zip from the legacy dataset registry."
            ) from exc

    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(dataset_zip, "r") as zf:
            zf.extractall(dataset_dir)
    except Exception as exc:
        raise RuntimeError("Failed to unpack movie_reviews.zip") from exc

    sample_files = list(dataset_dir.rglob("*.txt"))
    if not sample_files:
        raise FileNotFoundError(
            "movie_reviews download/unpack finished but no `.txt` samples were found in "
            f"{dataset_dir}."
        )

    return dataset_dir


def load_movie_reviews(
    *, max_examples: int | None = None, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Load movie-review texts and labels (`pos`/`neg`) from legacy XAutoLM data."""

    if max_examples is not None and max_examples <= 0:
        raise ValueError("max_examples must be > 0 when provided.")

    dataset_dir = ensure_movie_reviews_downloaded()
    sample_files = sorted(dataset_dir.rglob("*.txt"))
    if not sample_files:
        raise FileNotFoundError(f"No `.txt` samples found in {dataset_dir}.")

    rng = random.Random(seed)
    rng.shuffle(sample_files)

    texts: list[str] = []
    labels: list[str] = []

    for path in sample_files:
        path_str = str(path).lower()
        if "/neg/" in path_str or "\\neg\\" in path_str:
            label = "neg"
        elif "/pos/" in path_str or "\\pos\\" in path_str:
            label = "pos"
        else:
            continue

        texts.append(path.read_text(encoding="utf-8", errors="replace"))
        labels.append(label)

        if max_examples is not None and len(texts) >= max_examples:
            break

    if not texts:
        raise ValueError("movie_reviews load returned zero samples.")

    return texts, labels


def split_dataset(
    texts: Sequence[str],
    labels: Sequence[str],
    *,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Stratified split without external dependencies."""

    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length.")
    if not texts:
        raise ValueError("texts must not be empty.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be in (0, 1).")

    grouped: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        grouped.setdefault(str(label), []).append(idx)

    rng = random.Random(seed)

    test_indices: list[int] = []
    train_indices: list[int] = []
    for indices in grouped.values():
        local = list(indices)
        rng.shuffle(local)

        if len(local) == 1:
            train_indices.extend(local)
            continue

        n_test = int(round(len(local) * test_size))
        n_test = max(1, min(len(local) - 1, n_test))

        test_indices.extend(local[:n_test])
        train_indices.extend(local[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    x_train = [texts[i] for i in train_indices]
    y_train = [str(labels[i]) for i in train_indices]
    x_test = [texts[i] for i in test_indices]
    y_test = [str(labels[i]) for i in test_indices]

    if not x_train or not x_test:
        raise ValueError("split produced an empty train or test partition.")

    return x_train, y_train, x_test, y_test


def to_generative_labels(labels: Sequence[str]) -> list[str]:
    """Map legacy `pos`/`neg` labels into `positive`/`negative`."""

    mapped: list[str] = []
    for label in labels:
        normalized = str(label).strip().lower()
        if normalized in {"pos", "positive", "1", "true"}:
            mapped.append(SENTIMENT_POSITIVE)
        elif normalized in {"neg", "negative", "0", "false"}:
            mapped.append(SENTIMENT_NEGATIVE)
        else:
            raise ValueError(f"Unsupported sentiment label: {label!r}")
    return mapped


def build_sentiment_prompt(review: str, *, max_chars: int = 1600) -> str:
    """Build a constrained sentiment prompt for generative prediction."""

    if max_chars <= 0:
        raise ValueError("max_chars must be > 0.")

    cleaned = " ".join(str(review).split())
    clipped = cleaned[:max_chars]
    return (
        "Classify the sentiment of the movie review. "
        "Respond with exactly one word: positive or negative.\n"
        f"Review: {clipped}\n"
        "Sentiment:"
    )


def build_sentiment_prompts(
    reviews: Sequence[str], *, max_chars: int = 1600
) -> list[str]:
    return [build_sentiment_prompt(review, max_chars=max_chars) for review in reviews]


def normalize_sentiment_label(raw_output: str) -> str | None:
    """Extract `positive`/`negative` from free-form model output."""

    lowered = str(raw_output).strip().lower()

    word_match = re.search(r"\b(positive|negative)\b", lowered)
    if word_match:
        token = word_match.group(1)
        if token == SENTIMENT_POSITIVE:
            return SENTIMENT_POSITIVE
        return SENTIMENT_NEGATIVE

    if lowered.startswith("pos"):
        return SENTIMENT_POSITIVE
    if lowered.startswith("neg"):
        return SENTIMENT_NEGATIVE

    return None


def compute_accuracy(predicted: Sequence[str | None], expected: Sequence[str]) -> float:
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected must have the same length.")
    if not expected:
        raise ValueError("expected must not be empty.")

    correct = 0
    for pred, exp in zip(predicted, expected, strict=True):
        if pred == exp:
            correct += 1
    return correct / len(expected)


def compute_macro_f1(predicted: Sequence[str | None], expected: Sequence[str]) -> float:
    """Compute macro-F1 over expected sentiment classes.

    Predictions outside the expected label set (including ``None``) are treated as
    misses for the true class and do not count as true positives for any class.
    """

    if len(predicted) != len(expected):
        raise ValueError("predicted and expected must have the same length.")
    if not expected:
        raise ValueError("expected must not be empty.")

    labels = sorted(set(expected))
    if not labels:
        raise ValueError("expected must contain at least one class label.")

    f1_values: list[float] = []
    for label in labels:
        tp = 0
        fp = 0
        fn = 0
        for pred, exp in zip(predicted, expected, strict=True):
            pred_label = pred if pred in labels else None
            if pred_label == label and exp == label:
                tp += 1
            elif pred_label == label and exp != label:
                fp += 1
            elif exp == label and pred_label != label:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        f1_values.append(f1)

    return sum(f1_values) / len(f1_values)


def build_sentiment_task(
    *,
    texts: Sequence[str],
    labels: Sequence[str],
    test_size: float,
    seed: int,
    max_review_chars: int,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Build a prompt-label sentiment task from raw texts/labels.

    Returns:
        train_prompts, train_labels, test_prompts, test_labels
    """

    x_train, y_train, x_test, y_test = split_dataset(
        texts,
        labels,
        test_size=test_size,
        seed=seed,
    )
    train_labels = to_generative_labels(y_train)
    test_labels = to_generative_labels(y_test)
    train_prompts = build_sentiment_prompts(x_train, max_chars=max_review_chars)
    test_prompts = build_sentiment_prompts(x_test, max_chars=max_review_chars)
    return train_prompts, train_labels, test_prompts, test_labels


def build_movie_reviews_sentiment_task(
    *,
    max_examples: int,
    test_size: float,
    seed: int,
    max_review_chars: int,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Load legacy movie_reviews and build the prompt-label sentiment task."""

    texts, labels = load_movie_reviews(max_examples=max_examples, seed=seed)
    return build_sentiment_task(
        texts=texts,
        labels=labels,
        test_size=test_size,
        seed=seed,
        max_review_chars=max_review_chars,
    )


@metric(maximize=True)
def sentiment_accuracy(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    """Accuracy for generative sentiment labels.

    `y_pred` is free-form generated text; we normalize to `positive|negative`.
    """

    expected = to_generative_labels([str(v) for v in cast(Sequence[object], y_ref)])
    normalized_pred = [
        normalize_sentiment_label(str(v)) for v in cast(Sequence[object], y_pred)
    ]
    return compute_accuracy(normalized_pred, expected)


@metric(maximize=True)
def sentiment_f1_macro(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    """Macro-F1 for generative sentiment labels."""

    expected = to_generative_labels([str(v) for v in cast(Sequence[object], y_ref)])
    normalized_pred = [
        normalize_sentiment_label(str(v)) for v in cast(Sequence[object], y_pred)
    ]
    return compute_macro_f1(normalized_pred, expected)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            newline="",
        ) as handle:
            handle.write(text)
            temp_path = Path(handle.name)
        os.replace(temp_path, path)
    except Exception:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(payload, indent=2))


def write_predictions_csv(
    path: Path,
    *,
    prompts: Sequence[str],
    labels: Sequence[str],
    raw_predictions: Sequence[str],
    normalized_predictions: Sequence[str | None],
) -> None:
    if not (
        len(prompts)
        == len(labels)
        == len(raw_predictions)
        == len(normalized_predictions)
    ):
        raise ValueError("All prediction columns must have the same length.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prompt", "label", "raw_prediction", "normalized_prediction"])
        for prompt, label, raw, normalized in zip(
            prompts,
            labels,
            raw_predictions,
            normalized_predictions,
            strict=True,
        ):
            writer.writerow([prompt, label, raw, normalized or ""])
