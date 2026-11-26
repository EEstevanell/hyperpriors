"""`hierarchical-redacted` arms are `hierarchical` with only the dataset description swapped.

Each redacted module must hand its runner exactly the keyword arguments its
`hierarchical` sibling does, except `example_name` (suffixed `_redacted`) and the
dataset description (top-level and inside the LLM config), which must be the
dataset's de-identified paraphrase.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest

from hypergoal.examples import (
    ag_news_data,
    imdb_data,
    liar_data,
    olid_data,
    sst2_data,
    trec6_data,
    twenty_newsgroups_data,
)
from hypergoal.experiments.catalog import plan_experiment_suite

_CLASSICAL_RUNNER = "run_text_classification_train_only_experiment"
_ENCODER_RUNNER = "run_text_classification_encoder_finetune_experiment"
_COMBINED_RUNNER = "run_text_classification_combined_experiment"

# dataset -> (original description, redacted description, identifying tokens)
_DESCRIPTIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "sst2": (
        sst2_data.SST2_DATASET_DESCRIPTION,
        sst2_data.SST2_DATASET_DESCRIPTION_REDACTED,
        ("sst", "stanford", "treebank"),
    ),
    "ag-news": (
        ag_news_data.AG_NEWS_DATASET_DESCRIPTION,
        ag_news_data.AG_NEWS_DATASET_DESCRIPTION_REDACTED,
        ("ag news", "2,000", "world", "science_technology"),
    ),
    "imdb": (
        imdb_data.IMDB_SENTIMENT_DATASET_DESCRIPTION,
        imdb_data.IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED,
        ("imdb", "large movie review", "50,000", "25,000"),
    ),
    "liar": (
        liar_data.LIAR_DATASET_DESCRIPTION,
        liar_data.LIAR_DATASET_DESCRIPTION_REDACTED,
        (
            "liar",
            "politifact",
            "pants-fire",
            "barely-true",
            "half-true",
            "mostly-true",
        ),
    ),
    "olid": (
        olid_data.OLID_DATASET_DESCRIPTION,
        olid_data.OLID_DATASET_DESCRIPTION_REDACTED,
        ("olid", "offenseval", "subtask", "tweet", "twitter"),
    ),
    "trec-6": (
        trec6_data.TREC6_DATASET_DESCRIPTION,
        trec6_data.TREC6_DATASET_DESCRIPTION_REDACTED,
        ("trec", "abbreviation", "entity", "human", "location", "numeric"),
    ),
    "twenty-newsgroups": (
        twenty_newsgroups_data.TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
        twenty_newsgroups_data.TWENTY_NEWSGROUPS_DATASET_DESCRIPTION_REDACTED,
        ("newsgroup", "usenet", "20news", "20-class"),
    ),
}

# (sibling module, runner symbol patched in both modules, dataset)
_SIBLINGS: tuple[tuple[str, str, str], ...] = (
    ("sst2_hyperpriors_hierarchical", _CLASSICAL_RUNNER, "sst2"),
    ("ag_news_hyperpriors_hierarchical", _CLASSICAL_RUNNER, "ag-news"),
    ("imdb_hyperpriors_hierarchical", "run_imdb_train_only_experiment", "imdb"),
    ("liar_hyperpriors_hierarchical", _CLASSICAL_RUNNER, "liar"),
    ("olid_hyperpriors_hierarchical", _CLASSICAL_RUNNER, "olid"),
    ("trec6_hyperpriors_hierarchical", _CLASSICAL_RUNNER, "trec-6"),
    (
        "twenty_newsgroups_hyperpriors_hierarchical",
        _CLASSICAL_RUNNER,
        "twenty-newsgroups",
    ),
    ("ag_news_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER, "ag-news"),
    ("imdb_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER, "imdb"),
    ("liar_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER, "liar"),
    ("sst2_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER, "sst2"),
    (
        "ag_news_combined_experiment_hyperpriors_hierarchical",
        _COMBINED_RUNNER,
        "ag-news",
    ),
    ("imdb_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER, "imdb"),
    ("liar_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER, "liar"),
    ("sst2_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER, "sst2"),
)

_SUITES: tuple[str, ...] = (
    "sst2",
    "ag-news",
    "imdb",
    "liar",
    "olid",
    "trec-6",
    "twenty-newsgroups",
    "ag-news-encoder-finetune",
    "imdb-encoder-finetune",
    "liar-encoder-finetune",
    "sst2-encoder-finetune",
    "ag-news-combined",
    "imdb-combined",
    "liar-combined",
    "sst2-combined",
)


def _captured_kwargs(
    monkeypatch: pytest.MonkeyPatch, module_name: str, runner: str
) -> dict[str, object]:
    module = importlib.import_module(f"hypergoal.examples.experiments.{module_name}")
    captured: dict[str, object] = {}

    def _fake_runner(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(module, runner, _fake_runner)
    assert module.run_example(run_id="redacted-test", seed=47) == {"ok": True}
    return captured


@pytest.mark.parametrize("dataset", sorted(_DESCRIPTIONS))
def test_redacted_description_drops_identifying_tokens(dataset: str) -> None:
    original, redacted, forbidden_tokens = _DESCRIPTIONS[dataset]

    assert redacted != original
    lowered = redacted.lower()
    for token in forbidden_tokens:
        assert token not in lowered


@pytest.mark.parametrize(("sibling", "runner", "dataset"), _SIBLINGS)
def test_redacted_arm_only_swaps_example_name_and_dataset_description(
    monkeypatch: pytest.MonkeyPatch, sibling: str, runner: str, dataset: str
) -> None:
    original, redacted_description, _ = _DESCRIPTIONS[dataset]
    base = _captured_kwargs(monkeypatch, sibling, runner)
    redacted = _captured_kwargs(monkeypatch, f"{sibling}_redacted", runner)

    assert redacted["example_name"] == f"{base['example_name']}_redacted"
    assert base.get("dataset_description", original) == original
    assert redacted.get("dataset_description", redacted_description) == (
        redacted_description
    )
    base_llm = base.pop("llm")
    redacted_llm = redacted.pop("llm")
    assert getattr(base_llm, "dataset_description") == original
    assert redacted_llm == dataclasses.replace(
        base_llm, dataset_description=redacted_description
    )
    for kwargs in (base, redacted):
        kwargs.pop("example_name")
        kwargs.pop("dataset_description", None)
    assert redacted == base


@pytest.mark.parametrize("suite", _SUITES)
def test_redacted_suite_arm_mirrors_hierarchical_launch_settings(
    tmp_path: Path, suite: str
) -> None:
    def _plan(approach: str) -> list[tuple[int, str, str, tuple[str, ...]]]:
        tasks = plan_experiment_suite(
            f"{suite}/{approach}",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )
        return [
            (task.seed, task.example_name, task.profile_name, task.required_env)
            for task in tasks
        ]

    base = _plan("hierarchical")
    redacted = _plan("hierarchical-redacted")

    assert [
        (seed, f"{example}_redacted", profile, env)
        for seed, example, profile, env in base
    ] == redacted
