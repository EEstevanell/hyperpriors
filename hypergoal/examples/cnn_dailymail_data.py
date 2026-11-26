"""CNN/DailyMail text-generation benchmark loader."""

from __future__ import annotations

from collections.abc import Mapping

from datasets import load_dataset

from .movie_reviews_data import configure_example_runtime
from .text_generation_data import TextGenerationBenchmarkDataset

CNN_DAILYMAIL_DATASET_DESCRIPTION = (
    "CNN/DailyMail is an English news summarization benchmark pairing long-form "
    "news articles with abstractive highlights."
)


def _require_columns(
    row: Mapping[str, object],
    *,
    required_columns: tuple[str, ...],
    split_name: str,
) -> None:
    missing = [name for name in required_columns if name not in row]
    if missing:
        raise ValueError(
            f"CNN/DailyMail split '{split_name}' is missing required columns {missing}."
        )


def _build_prompt(article: str) -> str:
    return (
        "Summarize the following article.\n\n" "Article:\n" f"{article}\n\n" "Summary:"
    )


def _extract_split(
    split, *, split_name: str
) -> tuple[list[str], list[str], list[tuple[str, ...]]]:
    prompts: list[str] = []
    targets: list[str] = []
    reference_sets: list[tuple[str, ...]] = []
    for row in split:
        mapping = dict(row)
        _require_columns(
            mapping,
            required_columns=("article", "highlights"),
            split_name=split_name,
        )
        article = str(mapping["article"]).strip()
        summary = str(mapping["highlights"]).strip()
        if not article or not summary:
            raise ValueError(
                f"CNN/DailyMail split '{split_name}' contains an empty article or summary."
            )
        prompts.append(_build_prompt(article))
        targets.append(summary)
        reference_sets.append((summary,))
    if not prompts:
        raise ValueError(f"CNN/DailyMail split '{split_name}' is empty.")
    return prompts, targets, reference_sets


def load_cnn_dailymail_benchmark() -> TextGenerationBenchmarkDataset:
    """Load CNN/DailyMail with train+validation search pool and official test holdout."""

    configure_example_runtime()
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0")

    train_prompts, train_targets, train_reference_sets = _extract_split(
        dataset["train"],
        split_name="train",
    )
    validation_prompts, validation_targets, validation_reference_sets = _extract_split(
        dataset["validation"],
        split_name="validation",
    )
    test_prompts, test_targets, test_reference_sets = _extract_split(
        dataset["test"],
        split_name="test",
    )

    return TextGenerationBenchmarkDataset(
        search_prompts=train_prompts + validation_prompts,
        search_targets=train_targets + validation_targets,
        search_reference_sets=train_reference_sets + validation_reference_sets,
        official_test_prompts=test_prompts,
        official_test_targets=test_targets,
        official_test_reference_sets=test_reference_sets,
        train_split_names=("train", "validation"),
        test_split_name="test",
        task_kind="summarization",
    )
