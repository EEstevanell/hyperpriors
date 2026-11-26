"""E2E NLG text-generation benchmark loader."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from datasets import load_dataset

from .movie_reviews_data import configure_example_runtime
from .text_generation_data import TextGenerationBenchmarkDataset

E2E_NLG_DATASET_DESCRIPTION = (
    "E2E NLG is a restaurant-domain data-to-text benchmark where structured "
    "meaning representations are verbalized as natural language descriptions."
)

_TRAIN_URL = (
    "https://github.com/tuetschek/e2e-cleaning/raw/master/cleaned-data/"
    "train-fixed.no-ol.csv"
)
_VALIDATION_URL = (
    "https://raw.githubusercontent.com/jordiclive/GEM_datasets/main/e2e/validation.json"
)
_TEST_URL = (
    "https://raw.githubusercontent.com/jordiclive/GEM_datasets/main/e2e/test.json"
)


def _extract_meaning_representation(
    row: Mapping[str, object], *, split_name: str
) -> str:
    for key in ("meaning_representation", "mr"):
        if key in row:
            meaning_representation = str(row[key]).strip()
            if not meaning_representation:
                raise ValueError(
                    f"E2E NLG split '{split_name}' contains an empty meaning representation."
                )
            return meaning_representation
    raise ValueError(
        "E2E NLG split "
        f"{split_name!r} is missing a meaning representation column "
        "(expected one of 'meaning_representation' or 'mr')."
    )


def _build_prompt(meaning_representation: str) -> str:
    return (
        "Generate a natural language restaurant description from this meaning "
        "representation.\n\n"
        "Meaning representation:\n"
        f"{meaning_representation}\n\n"
        "Description:"
    )


def _reference_tuple_from_row(
    row: Mapping[str, object], *, split_name: str
) -> tuple[str, ...]:
    raw_references = row.get("references")
    references: list[str] = []
    if isinstance(raw_references, Sequence) and not isinstance(raw_references, str):
        for value in raw_references:
            text = str(value).strip()
            if text:
                references.append(text)
    for key in ("target", "ref"):
        raw_target = row.get(key)
        if raw_target is None:
            continue
        target = str(raw_target).strip()
        if target:
            references.insert(0, target)
            break
    deduped: list[str] = []
    seen: set[str] = set()
    for reference in references:
        if reference not in seen:
            deduped.append(reference)
            seen.add(reference)
    if not deduped:
        raise ValueError(
            f"E2E NLG split '{split_name}' contains a row with no references."
        )
    return tuple(deduped)


def _merge_split_rows(
    split, *, split_name: str, require_target: bool
) -> tuple[list[str], list[str], list[tuple[str, ...]]]:
    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for row in split:
        mapping = dict(row)
        meaning_representation = _extract_meaning_representation(
            mapping,
            split_name=split_name,
        )
        references = _reference_tuple_from_row(mapping, split_name=split_name)
        if require_target and "target" not in mapping and "ref" not in mapping:
            raise ValueError(
                f"E2E NLG split '{split_name}' is missing a target/reference text column "
                "(expected one of 'target' or 'ref')."
            )
        if meaning_representation not in grouped:
            grouped[meaning_representation] = []
            order.append(meaning_representation)
        for reference in references:
            if reference not in grouped[meaning_representation]:
                grouped[meaning_representation].append(reference)
    if not order:
        raise ValueError(f"E2E NLG split '{split_name}' is empty.")

    prompts = [_build_prompt(mr) for mr in order]
    reference_sets = [tuple(grouped[mr]) for mr in order]
    targets = [references[0] for references in reference_sets]
    return prompts, targets, reference_sets


def load_e2e_nlg_benchmark() -> TextGenerationBenchmarkDataset:
    """Load E2E NLG with train+validation search pool and official test holdout."""

    configure_example_runtime()
    train_dataset = load_dataset("csv", data_files={"train": _TRAIN_URL})
    eval_dataset = load_dataset(
        "json",
        data_files={"validation": _VALIDATION_URL, "test": _TEST_URL},
        field="test",
    )

    train_prompts, train_targets, train_reference_sets = _merge_split_rows(
        train_dataset["train"],
        split_name="train",
        require_target=True,
    )
    validation_prompts, validation_targets, validation_reference_sets = (
        _merge_split_rows(
            eval_dataset["validation"],
            split_name="validation",
            require_target=False,
        )
    )
    test_prompts, test_targets, test_reference_sets = _merge_split_rows(
        eval_dataset["test"],
        split_name="test",
        require_target=False,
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
        task_kind="data-to-text",
    )
