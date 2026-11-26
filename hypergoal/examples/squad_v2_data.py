"""SQuAD 2.0 text-generation benchmark loader."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from datasets import load_dataset

from .movie_reviews_data import configure_example_runtime
from .text_generation_data import TextGenerationBenchmarkDataset

SQUAD_V2_DATASET_DESCRIPTION = (
    "SQuAD 2.0 is an English question-answering benchmark pairing context "
    "paragraphs and questions with answer strings, including unanswerable cases."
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
            f"SQuAD v2 split '{split_name}' is missing required columns {missing}."
        )


def _build_prompt(context: str, question: str) -> str:
    return (
        "Answer the question using only the provided context. No answer is valid if "
        "the context does not support one. In that case, answer with an empty "
        "string.\n\n"
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer:"
    )


def _extract_references(answers: object, *, split_name: str) -> tuple[str, ...]:
    if not isinstance(answers, Mapping):
        raise ValueError(
            f"SQuAD v2 split '{split_name}' has an invalid answers payload: {answers!r}."
        )
    raw_texts = answers.get("text")
    if not isinstance(raw_texts, Sequence) or isinstance(raw_texts, str):
        raise ValueError(
            f"SQuAD v2 split '{split_name}' answers.text must be a sequence of strings."
        )
    references = tuple(str(text).strip() for text in raw_texts if str(text).strip())
    if references:
        return references
    return ("",)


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
            required_columns=("context", "question", "answers"),
            split_name=split_name,
        )
        context = str(mapping["context"]).strip()
        question = str(mapping["question"]).strip()
        if not context or not question:
            raise ValueError(
                f"SQuAD v2 split '{split_name}' contains an empty context or question."
            )
        references = _extract_references(mapping["answers"], split_name=split_name)
        prompts.append(_build_prompt(context, question))
        targets.append(references[0])
        reference_sets.append(references)
    if not prompts:
        raise ValueError(f"SQuAD v2 split '{split_name}' is empty.")
    return prompts, targets, reference_sets


def load_squad_v2_benchmark() -> TextGenerationBenchmarkDataset:
    """Load SQuAD 2.0 with train search pool and validation holdout."""

    configure_example_runtime()
    dataset = load_dataset("rajpurkar/squad_v2")

    train_prompts, train_targets, train_reference_sets = _extract_split(
        dataset["train"],
        split_name="train",
    )
    validation_prompts, validation_targets, validation_reference_sets = _extract_split(
        dataset["validation"],
        split_name="validation",
    )

    return TextGenerationBenchmarkDataset(
        search_prompts=train_prompts,
        search_targets=train_targets,
        search_reference_sets=train_reference_sets,
        official_test_prompts=validation_prompts,
        official_test_targets=validation_targets,
        official_test_reference_sets=validation_reference_sets,
        train_split_names=("train",),
        test_split_name="validation",
        task_kind="question-answering",
    )
