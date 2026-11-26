"""`hierarchical-glm` arms are `hierarchical` with only the advisor model swapped.

Each GLM module must hand its runner exactly the keyword arguments its `hierarchical`
sibling does, except `example_name` (suffixed `_glm`) and `llm.model`
(GLM-5.3-Flash instead of the operator default).
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest

from hypergoal.examples.experiments import imdb_experiment_common
from hypergoal.experiments.catalog import plan_experiment_suite

_GLM_MODEL = "accounts/fireworks/models/glm-5p3-flash"

_CLASSICAL_RUNNER = "run_text_classification_train_only_experiment"
_ENCODER_RUNNER = "run_text_classification_encoder_finetune_experiment"
_COMBINED_RUNNER = "run_text_classification_combined_experiment"

# (sibling module, runner symbol patched in both modules)
_SIBLINGS: tuple[tuple[str, str], ...] = (
    ("sst2_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("ag_news_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("imdb_hyperpriors_hierarchical", "run_imdb_train_only_experiment"),
    ("liar_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("olid_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("trec6_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("twenty_newsgroups_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("ag_news_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("imdb_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("liar_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("sst2_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("ag_news_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("imdb_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("liar_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("sst2_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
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
    assert module.run_example(run_id="glm-test", seed=47) == {"ok": True}
    return captured


def test_glm_model_constant_is_shared_by_every_experiment_common() -> None:
    from hypergoal.examples.experiments import (
        text_classification_combined_experiment_common as combined_common,
    )
    from hypergoal.examples.experiments import (
        text_classification_encoder_finetune_experiment_common as encoder_common,
    )
    from hypergoal.examples.experiments import (
        text_classification_experiment_common as classical_common,
    )

    assert imdb_experiment_common.GLM_5P3_FLASH_MODEL == _GLM_MODEL
    for common in (classical_common, encoder_common, combined_common):
        assert common.GLM_5P3_FLASH_MODEL is imdb_experiment_common.GLM_5P3_FLASH_MODEL
        default_llm = common.build_llm_run_config(dataset_description="d")
        assert default_llm.model == imdb_experiment_common.MAIN_ADVISOR_MODEL
        assert default_llm.model == _GLM_MODEL
        assert default_llm.reasoning_effort == "low"


@pytest.mark.parametrize(("sibling", "runner"), _SIBLINGS)
def test_glm_arm_only_swaps_example_name_and_advisor_model(
    monkeypatch: pytest.MonkeyPatch, sibling: str, runner: str
) -> None:
    base = _captured_kwargs(monkeypatch, sibling, runner)
    glm = _captured_kwargs(monkeypatch, f"{sibling}_glm", runner)

    assert glm["example_name"] == f"{base['example_name']}_glm"
    base_llm = base.pop("llm")
    glm_llm = glm.pop("llm")
    # GLM is the main advisor, so the GLM arm's LLM config equals its
    # sibling's.
    assert getattr(base_llm, "model") == imdb_experiment_common.MAIN_ADVISOR_MODEL
    assert getattr(glm_llm, "model") == _GLM_MODEL
    assert glm_llm == dataclasses.replace(base_llm, model=_GLM_MODEL)
    base.pop("example_name")
    glm.pop("example_name")
    assert glm == base


@pytest.mark.parametrize("suite", _SUITES)
def test_glm_suite_arm_mirrors_hierarchical_launch_settings(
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
    glm = _plan("hierarchical-glm")

    assert [
        (seed, f"{example}_glm", profile, env) for seed, example, profile, env in base
    ] == glm
