"""Predefined validation partitions across the four text-classification run paths.

A dataset with a validation partition (SST-2 official partitions) must fit
AutoML on train + validation with `validation_start` marking the validation
rows, refit the official-test candidate on the same rows, never touch the test
rows before the final evaluation, and extend `dataset_protocol`. Without one,
every path keeps its random holdout and its exact protocol keys.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hypergoal.api import RunHyperpriorsConfig
from hypergoal.examples import imdb_search_sklearn_nltk_common as classical_runtime
from hypergoal.examples.experiments import (
    sst2_hyperpriors_hierarchical_20b as sst2_hierarchical_20b,
)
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
from hypergoal.examples.imdb_benchmark import OfficialTestEvaluation
from hypergoal.examples.sst2_data import SST2_DATASET_DESCRIPTION
from hypergoal.examples.text_classification_data import (
    TextClassificationBenchmarkDataset,
)
from hypergoal.examples.text_classification_search_sklearn_nltk_common import (
    run_text_classification_search_example,
)

_TRAIN_TEXTS = ["alpha", "beta", "gamma", "delta"]
_TRAIN_LABELS = ["pos", "neg", "pos", "neg"]
_VALIDATION_TEXTS = ["epsilon", "zeta"]
_VALIDATION_LABELS = ["neg", "pos"]
_TEST_TEXTS = ["omega", "sigma"]
_TEST_LABELS = ["neg", "pos"]
_PROTOCOL_ID = "sst2-official-partitions-v1"

_CLASSICAL_PROTOCOL_KEYS = [
    "benchmark_mode",
    "train_split_names",
    "test_split_name",
    "train_includes_eval_split",
    "search_samples",
    "official_test_samples",
]
_ARM_B_PROTOCOL_KEYS = [
    "benchmark_mode",
    "dataset_name",
    "dataset_description",
    *_CLASSICAL_PROTOCOL_KEYS[1:],
]
_VALIDATION_PROTOCOL = {
    "protocol_id": _PROTOCOL_ID,
    "validation_split_name": "validation",
    "validation_samples": len(_VALIDATION_TEXTS),
}


def _dataset(*, with_validation: bool) -> TextClassificationBenchmarkDataset:
    return TextClassificationBenchmarkDataset(
        search_texts=list(_TRAIN_TEXTS),
        search_labels=list(_TRAIN_LABELS),
        official_test_texts=list(_TEST_TEXTS),
        official_test_labels=list(_TEST_LABELS),
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=with_validation,
        validation_texts=list(_VALIDATION_TEXTS) if with_validation else None,
        validation_labels=list(_VALIDATION_LABELS) if with_validation else None,
        validation_split_name="validation" if with_validation else None,
        protocol_id=_PROTOCOL_ID if with_validation else None,
    )


def _install_fake_run(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    tmp_path: Path,
) -> dict[str, object]:
    """Replace search, official-test replay, and artifact writing in `module`."""

    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, *, input_types: object, output_type: object) -> None:
            _ = input_types, output_type

        def fit(
            self,
            X: list[str],
            y: list[str],
            *,
            objectives: list[str],
            observables: list[str],
            run: object,
        ) -> SimpleNamespace:
            _ = objectives, observables
            captured["fit_texts"] = list(X)
            captured["fit_labels"] = list(y)
            captured["evaluation"] = getattr(run, "evaluation")
            run_root = tmp_path / "run"
            return SimpleNamespace(
                results=[object()],
                run_root=run_root,
                artifacts_root=run_root / "artifacts",
                run_config_metadata={"logging": {"search_log_mode": "compact"}},
            )

    def _fake_evaluate_top_k_on_official_test(
        **kwargs: object,
    ) -> list[OfficialTestEvaluation]:
        captured["refit_texts"] = kwargs["X_train"]
        captured["refit_labels"] = kwargs["y_train"]
        captured["test_texts"] = kwargs["X_test"]
        captured["top_k"] = kwargs["top_k"]
        return [
            OfficialTestEvaluation(
                pipeline_hash="best",
                pipeline_repr="Pipeline<best>()",
                generation=0,
                source="base",
                evaluation_id="eval-001",
                search_validation_fitness=(0.8,),
                official_test_metrics={"f1_macro": 0.8, "accuracy": 0.8},
            )
        ]

    def _fake_build_benchmark_summary_payload(**kwargs: object) -> dict[str, object]:
        captured["summary_kwargs"] = kwargs
        return {}

    monkeypatch.setattr(module, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        module,
        "select_best_result",
        lambda *_args, **_kwargs: SimpleNamespace(fitness=(0.8,), pipeline_hash="b"),
    )
    monkeypatch.setattr(module, "extract_search_status", lambda _run: {})
    monkeypatch.setattr(
        module, "evaluate_top_k_on_official_test", _fake_evaluate_top_k_on_official_test
    )
    monkeypatch.setattr(
        module, "build_benchmark_summary_payload", _fake_build_benchmark_summary_payload
    )
    monkeypatch.setattr(module, "write_official_test_progress", lambda **_kwargs: None)
    monkeypatch.setattr(
        module, "write_completed_benchmark_artifacts", lambda **_kwargs: None
    )
    return captured


def _run_classical(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    dataset_name: str,
    with_validation: bool,
) -> dict[str, object]:
    captured = _install_fake_run(monkeypatch, classical_runtime, tmp_path)
    classical_common.run_text_classification_train_only_experiment(
        example_name=f"{dataset_name}_experiment_no_hyperpriors",
        dataset_name=dataset_name,
        dataset_description=f"{dataset_name} description",
        load_dataset=lambda: _dataset(with_validation=with_validation),
        run_id=f"{dataset_name}-run",
        seed=42,
        hyperpriors=RunHyperpriorsConfig(enabled=False),
        epsilon_greed=0.0,
    )
    return captured


def _stub_encoder_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encoder_common, "register_transformers_finetune_wrappers", dict)
    monkeypatch.setattr(
        encoder_common,
        "resolve_transformers_search_surface",
        lambda **kwargs: SimpleNamespace(
            search_space=kwargs["search_space"], summary_payload=dict
        ),
    )


def _stub_combined_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        combined_common, "register_text_classification_combined_contribs", dict
    )
    monkeypatch.setattr(
        combined_common,
        "resolve_text_classification_combined_search_inventory",
        lambda **_kwargs: {},
    )


def _stub_dilution_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dilution_common, "register_text_classification_dilution_contribs", dict
    )
    monkeypatch.setattr(
        dilution_common,
        "resolve_text_classification_dilution_search_inventory",
        lambda **_kwargs: {},
    )


_ARM_B_PATHS: list[tuple[ModuleType, str, Callable[[pytest.MonkeyPatch], None]]] = [
    (
        encoder_common,
        "run_text_classification_encoder_finetune_experiment",
        _stub_encoder_surface,
    ),
    (
        combined_common,
        "run_text_classification_combined_experiment",
        _stub_combined_surface,
    ),
    (
        dilution_common,
        "run_text_classification_dilution_experiment",
        _stub_dilution_surface,
    ),
]


def _run_arm_b(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    module: ModuleType,
    runner_name: str,
    stub_surface: Callable[[pytest.MonkeyPatch], None],
    dataset_name: str,
    with_validation: bool,
) -> dict[str, object]:
    captured = _install_fake_run(monkeypatch, module, tmp_path)
    stub_surface(monkeypatch)
    runner = getattr(module, runner_name)
    runner(
        example_name=f"{dataset_name}_arm_b_test",
        dataset_name=dataset_name,
        dataset_description=f"{dataset_name} description",
        load_dataset=lambda: _dataset(with_validation=with_validation),
        run_id=f"{dataset_name}-arm-b-run",
        seed=42,
    )
    return captured


def _summary_kwargs(captured: dict[str, object]) -> dict[str, object]:
    summary_kwargs = captured["summary_kwargs"]
    assert isinstance(summary_kwargs, dict)
    return summary_kwargs


def _dataset_protocol(captured: dict[str, object]) -> dict[str, object]:
    protocol = _summary_kwargs(captured)["dataset_protocol"]
    assert isinstance(protocol, dict)
    return protocol


def _assert_validation_partition_used(captured: dict[str, object]) -> None:
    train_and_validation = [*_TRAIN_TEXTS, *_VALIDATION_TEXTS]
    assert captured["fit_texts"] == train_and_validation
    assert captured["fit_labels"] == [*_TRAIN_LABELS, *_VALIDATION_LABELS]
    evaluation = captured["evaluation"]
    assert getattr(evaluation, "evaluation_mode") == "holdout"
    assert getattr(evaluation, "validation_start") == len(_TRAIN_TEXTS)
    assert getattr(evaluation, "test_size") is None
    assert getattr(evaluation, "stratify") is None
    # The final refit uses train + validation and never sees the test rows.
    assert captured["refit_texts"] == train_and_validation
    assert captured["refit_labels"] == [*_TRAIN_LABELS, *_VALIDATION_LABELS]
    assert set(_TEST_TEXTS).isdisjoint(train_and_validation)
    assert captured["test_texts"] == _TEST_TEXTS
    assert captured["top_k"] == 1
    summary_kwargs = _summary_kwargs(captured)
    assert summary_kwargs["test_size"] is None
    assert summary_kwargs["stratify"] is None
    protocol = _dataset_protocol(captured)
    assert protocol["search_samples"] == len(train_and_validation)
    assert protocol["official_test_samples"] == len(_TEST_TEXTS)
    assert {key: protocol[key] for key in _VALIDATION_PROTOCOL} == _VALIDATION_PROTOCOL


def _assert_random_holdout_unchanged(
    captured: dict[str, object],
    *,
    expected_top_k: int,
    expected_protocol_keys: list[str],
) -> None:
    assert captured["fit_texts"] == _TRAIN_TEXTS
    assert captured["refit_texts"] == _TRAIN_TEXTS
    evaluation = captured["evaluation"]
    assert getattr(evaluation, "validation_start") is None
    assert getattr(evaluation, "test_size") == 0.2
    assert getattr(evaluation, "stratify") is True
    assert captured["top_k"] == expected_top_k
    summary_kwargs = _summary_kwargs(captured)
    assert summary_kwargs["test_size"] == 0.2
    assert summary_kwargs["stratify"] is True
    protocol = _dataset_protocol(captured)
    assert list(protocol) == expected_protocol_keys
    assert protocol["search_samples"] == len(_TRAIN_TEXTS)


def test_classical_sst2_uses_validation_partition_and_top_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _run_classical(
        monkeypatch, tmp_path, dataset_name="sst2", with_validation=True
    )

    _assert_validation_partition_used(captured)
    protocol = _dataset_protocol(captured)
    assert list(protocol) == [*_CLASSICAL_PROTOCOL_KEYS, *_VALIDATION_PROTOCOL]


def test_classical_without_validation_partition_keeps_random_holdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _run_classical(
        monkeypatch, tmp_path, dataset_name="liar", with_validation=False
    )

    _assert_random_holdout_unchanged(
        captured, expected_top_k=2, expected_protocol_keys=_CLASSICAL_PROTOCOL_KEYS
    )


def test_classical_validation_partition_rejects_cv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_run(monkeypatch, classical_runtime, tmp_path)

    with pytest.raises(ValueError, match="requires holdout evaluation_mode"):
        run_text_classification_search_example(
            example_name="sst2_cv",
            dataset_name="sst2",
            dataset_description="sst2 description",
            load_dataset=lambda: _dataset(with_validation=True),
            run_id="sst2-cv",
            seed=42,
            search_timeout_s=60.0,
            evaluation_timeout_s=10.0,
            max_generations=1,
            population_size=2,
            evaluation_mode="cv",
            n_folds=3,
            objectives=["f1_macro"],
            observables=[],
            console_log_level="INFO",
            observability={},
            model_probabilities_artifacts_dirname="raw",
        )


@pytest.mark.parametrize(("module", "runner_name", "stub_surface"), _ARM_B_PATHS)
def test_arm_b_paths_use_validation_partition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ModuleType,
    runner_name: str,
    stub_surface: Callable[[pytest.MonkeyPatch], None],
) -> None:
    captured = _run_arm_b(
        monkeypatch,
        tmp_path,
        module=module,
        runner_name=runner_name,
        stub_surface=stub_surface,
        dataset_name="sst2",
        with_validation=True,
    )

    _assert_validation_partition_used(captured)
    protocol = _dataset_protocol(captured)
    assert list(protocol) == [*_ARM_B_PROTOCOL_KEYS, *_VALIDATION_PROTOCOL]


@pytest.mark.parametrize(("module", "runner_name", "stub_surface"), _ARM_B_PATHS)
def test_arm_b_paths_without_validation_partition_keep_random_holdout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ModuleType,
    runner_name: str,
    stub_surface: Callable[[pytest.MonkeyPatch], None],
) -> None:
    captured = _run_arm_b(
        monkeypatch,
        tmp_path,
        module=module,
        runner_name=runner_name,
        stub_surface=stub_surface,
        dataset_name="liar",
        with_validation=False,
    )

    _assert_random_holdout_unchanged(
        captured, expected_top_k=1, expected_protocol_keys=_ARM_B_PROTOCOL_KEYS
    )


def test_sst2_hierarchical_20b_forwards_gpt_oss_20b_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_train_only_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        sst2_hierarchical_20b,
        "run_text_classification_train_only_experiment",
        _fake_run_text_classification_train_only_experiment,
    )

    assert sst2_hierarchical_20b.run_example(run_id="sst2-20b-test", seed=46) == {
        "ok": True
    }
    assert captured["example_name"] == "sst2_experiment_hyperpriors_hierarchical_20b"
    assert captured["dataset_name"] == "sst2"
    assert (
        captured["hyperpriors"] is classical_common.HIERARCHICAL_HYPERPRIORS_RUN_CONFIG
    )
    llm = captured["llm"]
    assert getattr(llm, "model") == "accounts/fireworks/models/gpt-oss-20b"
    assert getattr(llm, "model") == classical_common.GPT_OSS_20B_MODEL
    assert getattr(llm, "dataset_description") == SST2_DATASET_DESCRIPTION
    assert getattr(llm, "timeout_s") == 300.0
    assert (
        classical_common.build_llm_run_config(
            dataset_description=SST2_DATASET_DESCRIPTION
        ).model
        == classical_common.MAIN_ADVISOR_MODEL
    )
