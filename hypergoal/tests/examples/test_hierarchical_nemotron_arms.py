"""`*-nemotron` arms are hierarchical arms with only the advisor model swapped.

Each Nemotron module must hand its runner exactly the keyword arguments its sibling
does, except `example_name` (suffixed `_nemotron`), `llm.model`
(Nemotron-Lightning-3.5-30B-A3B instead of the operator default) and the model's
decoding overrides (`advisor_decoding`).
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest

from hypergoal.examples.experiments import imdb_experiment_common
from hypergoal.examples.registry import get_example_spec
from hypergoal.experiments.catalog import plan_experiment_suite

_NEMOTRON_MODEL = "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"
_NEMOTRON_TEMPERATURE = 0.6
_NEMOTRON_MAX_OUTPUT_TOKENS = 32_768

_CLASSICAL_RUNNER = "run_text_classification_train_only_experiment"
_IMDB_RUNNER = "run_imdb_train_only_experiment"
_ENCODER_RUNNER = "run_text_classification_encoder_finetune_experiment"
_COMBINED_RUNNER = "run_text_classification_combined_experiment"
_DILUTION_RUNNER = "run_text_classification_dilution_experiment"
_GENERATION_RUNNER = "run_text_generation_finetune_experiment"

# (sibling module, runner symbol patched in both modules)
_SIBLINGS: tuple[tuple[str, str], ...] = (
    ("ag_news_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("imdb_hyperpriors_hierarchical", _IMDB_RUNNER),
    ("liar_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("sst2_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("olid_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("trec6_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("twenty_newsgroups_hyperpriors_hierarchical", _CLASSICAL_RUNNER),
    ("ag_news_hyperpriors_hierarchical_redacted", _CLASSICAL_RUNNER),
    ("imdb_hyperpriors_hierarchical_redacted", _IMDB_RUNNER),
    ("liar_hyperpriors_hierarchical_redacted", _CLASSICAL_RUNNER),
    ("sst2_hyperpriors_hierarchical_redacted", _CLASSICAL_RUNNER),
    ("imdb_hyperpriors_hierarchical_no_memory", _IMDB_RUNNER),
    ("imdb_hyperpriors_hierarchical_no_params", _IMDB_RUNNER),
    ("imdb_hyperpriors_hierarchical_no_verdicts", _IMDB_RUNNER),
    ("squad_v2_hyperpriors_hierarchical", _GENERATION_RUNNER),
    ("xsum_hyperpriors_hierarchical", _GENERATION_RUNNER),
    ("ag_news_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("imdb_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("liar_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("sst2_encoder_finetune_hyperpriors_hierarchical", _ENCODER_RUNNER),
    ("ag_news_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("imdb_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("liar_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("sst2_combined_experiment_hyperpriors_hierarchical", _COMBINED_RUNNER),
    ("ag_news_dilution_experiment_hyperpriors_hierarchical", _DILUTION_RUNNER),
    ("imdb_dilution_experiment_hyperpriors_hierarchical", _DILUTION_RUNNER),
    ("liar_dilution_experiment_hyperpriors_hierarchical", _DILUTION_RUNNER),
    ("sst2_dilution_experiment_hyperpriors_hierarchical", _DILUTION_RUNNER),
)

# (suite, sibling approach); the Nemotron approach is `<sibling approach>-nemotron`.
_SUITE_ARMS: tuple[tuple[str, str], ...] = (
    *(
        (suite, "hierarchical")
        for suite in (
            "ag-news",
            "imdb",
            "liar",
            "sst2",
            "olid",
            "trec-6",
            "twenty-newsgroups",
            "squad-v2",
            "xsum",
            *(
                f"{dataset}-{surface}"
                for surface in ("encoder-finetune", "combined", "dilution")
                for dataset in ("ag-news", "imdb", "liar", "sst2")
            ),
        )
    ),
    *(
        (suite, "hierarchical-redacted")
        for suite in ("ag-news", "imdb", "liar", "sst2")
    ),
    ("imdb", "hierarchical-no-memory"),
    ("imdb", "hierarchical-no-params"),
    ("imdb", "hierarchical-no-verdicts"),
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
    assert module.run_example(run_id="nemotron-test", seed=47) == {"ok": True}
    return captured


def test_nemotron_model_constant_is_shared_by_every_experiment_common() -> None:
    from hypergoal.examples.experiments import (
        text_classification_combined_experiment_common as combined_common,
    )
    from hypergoal.examples.experiments import (
        text_classification_dilution_experiment_common as dilution_common,
    )
    from hypergoal.examples.experiments import (
        text_classification_encoder_finetune_experiment_common as encoder_common,
    )
    from hypergoal.examples.experiments import (
        text_classification_experiment_common as classical_common,
    )
    from hypergoal.examples.experiments import (
        text_generation_experiment_common as generation_common,
    )

    root = imdb_experiment_common.NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL
    assert root == _NEMOTRON_MODEL
    for common in (
        classical_common,
        encoder_common,
        combined_common,
        dilution_common,
        generation_common,
    ):
        assert common.NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL is root
        default_llm = common.build_llm_run_config(dataset_description="d")
        assert default_llm.model == imdb_experiment_common.MAIN_ADVISOR_MODEL
        assert default_llm.temperature is None
        assert default_llm.max_output_tokens is None
        assert default_llm.reasoning_effort == "low"
        nemotron_llm = common.build_llm_run_config(dataset_description="d", model=root)
        assert nemotron_llm.temperature == _NEMOTRON_TEMPERATURE
        assert nemotron_llm.max_output_tokens == _NEMOTRON_MAX_OUTPUT_TOKENS
        assert nemotron_llm.reasoning_effort is None


def test_sibling_lists_cover_every_registered_nemotron_arm() -> None:
    from hypergoal.examples.registry import list_example_specs

    registered = {
        spec.entry_module.rsplit(".", 1)[1]
        for spec in list_example_specs()
        if spec.name.endswith("_nemotron")
    }
    assert registered == {f"{sibling}_nemotron" for sibling, _ in _SIBLINGS}
    assert len(_SUITE_ARMS) == len(_SIBLINGS)


@pytest.mark.parametrize(("sibling", "runner"), _SIBLINGS)
def test_nemotron_arm_only_swaps_example_name_advisor_model_and_decoding(
    monkeypatch: pytest.MonkeyPatch, sibling: str, runner: str
) -> None:
    base = _captured_kwargs(monkeypatch, sibling, runner)
    nemotron = _captured_kwargs(monkeypatch, f"{sibling}_nemotron", runner)

    assert nemotron["example_name"] == f"{base['example_name']}_nemotron"
    assert get_example_spec(str(nemotron["example_name"])) is not None
    base_llm = base.pop("llm")
    nemotron_llm = nemotron.pop("llm")
    assert getattr(base_llm, "model") == imdb_experiment_common.MAIN_ADVISOR_MODEL
    assert getattr(nemotron_llm, "model") == _NEMOTRON_MODEL
    assert nemotron_llm == dataclasses.replace(
        base_llm,
        model=_NEMOTRON_MODEL,
        temperature=_NEMOTRON_TEMPERATURE,
        max_output_tokens=_NEMOTRON_MAX_OUTPUT_TOKENS,
        reasoning_effort=None,
    )
    base.pop("example_name")
    nemotron.pop("example_name")
    assert nemotron == base


@pytest.mark.parametrize(("suite", "approach"), _SUITE_ARMS)
def test_nemotron_suite_arm_mirrors_sibling_launch_settings(
    tmp_path: Path, suite: str, approach: str
) -> None:
    def _plan(name: str) -> list[tuple[int, str, str, tuple[str, ...]]]:
        tasks = plan_experiment_suite(
            f"{suite}/{name}",
            ignore_seeds=frozenset(),
            project_root=tmp_path,
            replace_existing=False,
        )
        return [
            (task.seed, task.example_name, task.profile_name, task.required_env)
            for task in tasks
        ]

    base = _plan(approach)
    nemotron = _plan(f"{approach}-nemotron")

    assert [
        (seed, f"{example}_nemotron", profile, env)
        for seed, example, profile, env in base
    ] == nemotron
