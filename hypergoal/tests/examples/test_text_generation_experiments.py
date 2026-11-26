from __future__ import annotations

import json
import importlib.machinery
from pathlib import Path
import sys
import types
from typing import cast

import pytest

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")

    class _Dataset:  # pragma: no cover - test import stub only
        pass

    datasets_stub.Dataset = _Dataset
    datasets_stub.DatasetDict = dict
    datasets_stub.load_dataset = lambda *args, **kwargs: None
    datasets_stub.__spec__ = importlib.machinery.ModuleSpec("datasets", loader=None)
    sys.modules["datasets"] = datasets_stub

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.registry import AlgorithmEntry
from hypergoal.api import SearchSpace
from hypergoal.examples.cnn_dailymail_data import CNN_DAILYMAIL_DATASET_DESCRIPTION
from hypergoal.examples.e2e_nlg_data import E2E_NLG_DATASET_DESCRIPTION
from hypergoal.examples.experiments import (
    cnn_dailymail_finetune as cnn_dailymail_module,
)
from hypergoal.examples.experiments import e2e_nlg_finetune as e2e_nlg_module
from hypergoal.examples.experiments import (
    squad_v2_hyperpriors_heuristic as squad_v2_heuristic_module,
)
from hypergoal.examples.experiments import (
    squad_v2_hyperpriors_hierarchical as squad_v2_hierarchical_module,
)
from hypergoal.examples.experiments import (
    squad_v2_hyperpriors_llm as squad_v2_llm_module,
)
from hypergoal.examples.experiments import (
    squad_v2_no_hyperpriors as squad_v2_no_hp_module,
)
from hypergoal.examples.experiments import (
    text_generation_experiment_common as common,
)
from hypergoal.examples.experiments import (
    xsum_hyperpriors_heuristic as xsum_heuristic_module,
)
from hypergoal.examples.experiments import (
    xsum_hyperpriors_hierarchical as xsum_hierarchical_module,
)
from hypergoal.examples.experiments import xsum_hyperpriors_llm as xsum_llm_module
from hypergoal.examples.experiments import xsum_no_hyperpriors as xsum_no_hp_module
from hypergoal.examples.imdb_benchmark import OfficialTestEvaluation
from hypergoal.examples.squad_v2_data import SQUAD_V2_DATASET_DESCRIPTION
from hypergoal.examples.text_generation_data import TextGenerationBenchmarkDataset
from hypergoal.examples.xsum_data import XSUM_DATASET_DESCRIPTION
from hypergoal.types import GeneratedText, Prompt, Seq, VectorCategorical


class _DummyCausalFineTune(AlgorithmBase):
    def run(self, x: Seq[Prompt]) -> Seq[GeneratedText]:
        return []


class _DummySeq2SeqFineTune(AlgorithmBase):
    def run(self, x: Seq[Prompt]) -> Seq[GeneratedText]:
        return []


class _DummyClassifierFineTune(AlgorithmBase):
    def run(self, x: Seq[Prompt]) -> VectorCategorical:
        return []


class _DummyHeavyFineTune(AlgorithmBase):
    def run(self, x: Seq[Prompt]) -> Seq[GeneratedText]:
        return []


class _FakeResolvedSurface:
    def __init__(self, search_space: SearchSpace) -> None:
        self.search_space = search_space

    def summary_payload(self) -> dict[str, object]:
        return {
            "wrapper_inventory": [{"algorithm_name": "DummyCausalFineTune"}],
            "base_model_inventory": [{"algorithm_name": "DummyCausalBaseModel"}],
            "selector_tags": {"wrapper_include_tags": ["finetune"]},
            "contrib_provenance": {"package": "hypergoal_transformers"},
        }


def _read_json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _official_row(
    *,
    pipeline_hash: str,
    evaluation_id: str,
    official_test_metrics: dict[str, float],
    search_validation_fitness: tuple[float, ...] = (0.75,),
) -> OfficialTestEvaluation:
    return OfficialTestEvaluation(
        pipeline_hash=pipeline_hash,
        pipeline_repr=f"Pipeline<{pipeline_hash}>()",
        generation=0,
        source="base",
        evaluation_id=evaluation_id,
        search_validation_fitness=search_validation_fitness,
        official_test_metrics=official_test_metrics,
    )


def _benchmark_dataset(
    *, search_size: int, official_size: int
) -> TextGenerationBenchmarkDataset:
    return TextGenerationBenchmarkDataset(
        search_prompts=[f"prompt-{index}" for index in range(search_size)],
        search_targets=[f"target-{index}" for index in range(search_size)],
        search_reference_sets=[
            (f"ref-{index}", f"alt-{index}") for index in range(search_size)
        ],
        official_test_prompts=[
            f"official-prompt-{index}" for index in range(official_size)
        ],
        official_test_targets=[
            f"official-target-{index}" for index in range(official_size)
        ],
        official_test_reference_sets=[
            (f"official-ref-{index}", f"official-alt-{index}")
            for index in range(official_size)
        ],
        train_split_names=("train", "validation"),
        test_split_name="test",
        task_kind="summarization",
    )


def _install_fake_text_generation_run(
    *,
    monkeypatch,
    tmp_path: Path,
    evaluate_top_k_impl,
) -> Path:
    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            _ = input_types, output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            _ = X, y, objectives, observables, run

            class _FakeRun:
                def __init__(self) -> None:
                    self.results = [object()]
                    self.run_root = tmp_path / "run"
                    self.artifacts_root = self.run_root / "artifacts"
                    self.run_config_metadata = {
                        "logging": {"search_log_mode": "compact"}
                    }
                    self.success = True
                    self.termination_reason = "budget"
                    self.error_message = None
                    self.search_summary_path = self.run_root / "meta" / "summary.json"

                def load_search_summary(self) -> dict[str, object]:
                    return {
                        "schema_version": "v1",
                        "total_evaluated": 3,
                        "success_count": 3,
                        "error_count": 0,
                        "pareto_size": 1,
                    }

            return _FakeRun()

    class _BestResult:
        fitness = (0.75,)
        pipeline_hash = "best-pipeline"

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "preflight_text_generation_finetune_runtime",
        lambda: {},
    )
    monkeypatch.setattr(
        common,
        "register_text_generation_finetune_wrappers",
        lambda: {"package": "hypergoal_transformers"},
    )
    monkeypatch.setattr(
        common,
        "resolve_transformers_search_surface",
        lambda **kwargs: _FakeResolvedSurface(kwargs["search_space"]),
    )
    monkeypatch.setattr(common, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        common, "select_best_result", lambda *_args, **_kwargs: _BestResult()
    )
    monkeypatch.setattr(
        common,
        "evaluate_generation_top_k_on_official_test",
        evaluate_top_k_impl,
    )
    return tmp_path / "run"


def test_build_text_generation_finetune_search_space_excludes_non_generation_algorithms() -> (
    None
):
    registry = {
        "DummyCausalFineTune": AlgorithmEntry(
            cls=_DummyCausalFineTune,
            name="DummyCausalFineTune",
            tags=frozenset({"finetune", "text-generation"}),
        ),
        "DummySeq2SeqFineTune": AlgorithmEntry(
            cls=_DummySeq2SeqFineTune,
            name="DummySeq2SeqFineTune",
            tags=frozenset({"finetune", "text-generation-conditional"}),
        ),
        "DummyClassifierFineTune": AlgorithmEntry(
            cls=_DummyClassifierFineTune,
            name="DummyClassifierFineTune",
            tags=frozenset({"finetune", "encoder-classifier"}),
        ),
        "DummyHeavyFineTune": AlgorithmEntry(
            cls=_DummyHeavyFineTune,
            name="DummyHeavyFineTune",
            tags=frozenset({"finetune", "text-generation", "heavy"}),
        ),
    }

    space = common.build_text_generation_finetune_search_space()
    algorithms, metadata = space.resolve(registry=registry)

    assert algorithms == [_DummyCausalFineTune, _DummySeq2SeqFineTune]
    assert metadata["include_tags"] == ["finetune"]
    assert metadata["exclude_tags"] == ["encoder-classifier", "heavy"]


def test_build_canonical_text_generation_finetune_search_space_keeps_heavy_models() -> (
    None
):
    registry = {
        "DummyCausalFineTune": AlgorithmEntry(
            cls=_DummyCausalFineTune,
            name="DummyCausalFineTune",
            tags=frozenset({"finetune", "text-generation"}),
        ),
        "DummySeq2SeqFineTune": AlgorithmEntry(
            cls=_DummySeq2SeqFineTune,
            name="DummySeq2SeqFineTune",
            tags=frozenset({"finetune", "text-generation-conditional"}),
        ),
        "DummyClassifierFineTune": AlgorithmEntry(
            cls=_DummyClassifierFineTune,
            name="DummyClassifierFineTune",
            tags=frozenset({"finetune", "encoder-classifier"}),
        ),
        "DummyHeavyFineTune": AlgorithmEntry(
            cls=_DummyHeavyFineTune,
            name="DummyHeavyFineTune",
            tags=frozenset({"finetune", "text-generation", "heavy"}),
        ),
    }

    space = common.build_canonical_text_generation_finetune_search_space()
    algorithms, metadata = space.resolve(registry=registry)

    assert algorithms == [
        _DummyCausalFineTune,
        _DummySeq2SeqFineTune,
        _DummyHeavyFineTune,
    ]
    assert metadata["include_tags"] == ["finetune"]
    assert metadata["exclude_tags"] == ["encoder-classifier"]


@pytest.mark.parametrize("protocol_name", ["xsum", "squad-v2"])
def test_full_generation_benchmark_guard_includes_submission_datasets(
    protocol_name: str,
) -> None:
    assert common._uses_full_generation_benchmark(protocol_name) is True


def test_run_text_generation_finetune_experiment_caps_splits_and_uses_generation_search_space(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            captured["input_types"] = input_types
            captured["output_type"] = output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            captured["search_prompts"] = list(X)
            captured["search_targets"] = list(y)
            captured["objectives"] = list(objectives)
            captured["observables"] = list(observables)
            captured["search_space"] = run.search.search_space
            captured["hyperpriors"] = run.hyperpriors
            captured["llm"] = run.llm

            class _FakeRun:
                def __init__(self) -> None:
                    self.results = [object()]
                    self.run_root = tmp_path / "run"
                    self.artifacts_root = self.run_root / "artifacts"
                    self.run_config_metadata = {
                        "logging": {"search_log_mode": "compact"}
                    }
                    self.success = True
                    self.termination_reason = "budget"
                    self.error_message = None
                    self.search_summary_path = self.run_root / "meta" / "summary.json"

                def load_search_summary(self) -> dict[str, object]:
                    return {
                        "schema_version": "v1",
                        "total_evaluated": 3,
                        "success_count": 3,
                        "error_count": 0,
                        "pareto_size": 1,
                    }

            return _FakeRun()

    class _BestResult:
        fitness = (0.75,)
        pipeline_hash = "best-pipeline"

    def _fake_evaluate_top_k_on_official_test(**kwargs: object):
        captured["official_test_prompts"] = list(kwargs["official_test_prompts"])
        captured["official_test_reference_sets"] = list(
            kwargs["official_test_reference_sets"]
        )
        captured["metric_names"] = list(kwargs["metric_names"])
        captured["official_test_top_k"] = kwargs["top_k"]
        return []

    def _fake_build_benchmark_summary_payload(**kwargs: object) -> dict[str, object]:
        captured["summary_payload"] = kwargs
        return {"ok": True, "dataset_protocol": kwargs["dataset_protocol"]}

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "preflight_text_generation_finetune_runtime",
        lambda: {},
    )
    monkeypatch.setattr(
        common,
        "register_text_generation_finetune_wrappers",
        lambda: {"package": "hypergoal_transformers"},
    )
    monkeypatch.setattr(
        common,
        "resolve_transformers_search_surface",
        lambda **kwargs: _FakeResolvedSurface(kwargs["search_space"]),
    )
    monkeypatch.setattr(common, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        common, "select_best_result", lambda *_args, **_kwargs: _BestResult()
    )
    monkeypatch.setattr(
        common,
        "evaluate_generation_top_k_on_official_test",
        _fake_evaluate_top_k_on_official_test,
    )
    monkeypatch.setattr(
        common, "build_benchmark_summary_payload", _fake_build_benchmark_summary_payload
    )
    monkeypatch.setattr(
        common,
        "write_official_test_progress",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        common,
        "write_completed_benchmark_artifacts",
        lambda **_kwargs: None,
    )

    summary = common.run_text_generation_finetune_experiment(
        example_name="cnn_dailymail_experiment_finetune",
        protocol_name="cnn-dailymail",
        dataset_description=CNN_DAILYMAIL_DATASET_DESCRIPTION,
        load_dataset=lambda: _benchmark_dataset(search_size=2_000, official_size=400),
        run_id="cnn-dm-test",
        seed=42,
    )

    protocol = common.resolve_text_generation_protocol("cnn-dailymail")

    assert summary["ok"] is True
    assert len(captured["search_prompts"]) == protocol.search_pool_cap
    assert len(captured["search_targets"]) == protocol.search_pool_cap
    assert len(captured["official_test_prompts"]) == protocol.official_test_cap
    assert len(captured["official_test_reference_sets"]) == protocol.official_test_cap
    assert isinstance(captured["search_targets"][0], str)
    assert isinstance(captured["official_test_reference_sets"][0], tuple)
    assert captured["input_types"] == [Seq[Prompt]]
    assert captured["output_type"] is Seq[GeneratedText]
    assert captured["objectives"] == ["rouge_lsum_f1"]
    assert captured["observables"] == ["rouge1_f1", "rouge2_f1", "sacrebleu"]
    assert captured["metric_names"] == [
        "rouge_lsum_f1",
        "rouge1_f1",
        "rouge2_f1",
        "sacrebleu",
    ]
    assert captured["official_test_top_k"] == 1
    search_space = captured["search_space"]
    assert search_space.include_tags == frozenset({"finetune"})
    assert search_space.exclude_tags == frozenset({"heavy", "encoder-classifier"})
    assert summary["dataset_protocol"]["dataset_name"] == "cnn-dailymail"
    assert summary["dataset_protocol"]["search_pool_cap"] == protocol.search_pool_cap
    assert (
        summary["dataset_protocol"]["official_test_cap"] == protocol.official_test_cap
    )
    assert captured["summary_payload"]["official_test_top_k"] == 1
    assert captured["hyperpriors"].enabled is False
    assert captured["llm"].dataset_description is None
    assert summary["search_space_inventory"]["wrapper_inventory"] == [
        {"algorithm_name": "DummyCausalFineTune"}
    ]


@pytest.mark.parametrize(
    (
        "protocol_name",
        "example_name",
        "dataset_description",
        "search_size",
        "official_size",
        "expected_objectives",
        "expected_observables",
        "expected_metrics",
    ),
    [
        (
            "xsum",
            "xsum_experiment_no_hyperpriors",
            XSUM_DATASET_DESCRIPTION,
            1_100,
            300,
            ["rouge_lsum_f1"],
            ["rouge1_f1", "rouge2_f1", "sacrebleu"],
            ["rouge_lsum_f1", "rouge1_f1", "rouge2_f1", "sacrebleu"],
        ),
        (
            "squad-v2",
            "squad_v2_experiment_no_hyperpriors",
            SQUAD_V2_DATASET_DESCRIPTION,
            2_100,
            600,
            ["squad_token_f1"],
            ["squad_exact_match"],
            ["squad_token_f1", "squad_exact_match"],
        ),
    ],
)
def test_canonical_generation_runs_use_full_loaded_splits_and_generation_budget(
    monkeypatch,
    tmp_path: Path,
    protocol_name: str,
    example_name: str,
    dataset_description: str,
    search_size: int,
    official_size: int,
    expected_objectives: list[str],
    expected_observables: list[str],
    expected_metrics: list[str],
) -> None:
    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            _ = input_types, output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            captured["search_prompts"] = list(X)
            captured["search_targets"] = list(y)
            captured["objectives"] = list(objectives)
            captured["observables"] = list(observables)
            captured["search_space"] = run.search.search_space
            captured["search_count"] = len(list(X))
            captured["population_size"] = run.search.population_size
            captured["max_generations"] = run.search.max_generations

            class _FakeRun:
                def __init__(self) -> None:
                    self.results = [object()]
                    self.run_root = tmp_path / "run"
                    self.artifacts_root = self.run_root / "artifacts"
                    self.run_config_metadata = {
                        "logging": {"search_log_mode": "compact"}
                    }
                    self.success = True
                    self.termination_reason = "budget"
                    self.error_message = None
                    self.search_summary_path = self.run_root / "meta" / "summary.json"

                def load_search_summary(self) -> dict[str, object]:
                    return {
                        "schema_version": "v1",
                        "total_evaluated": 1,
                        "success_count": 1,
                        "error_count": 0,
                        "pareto_size": 1,
                    }

            return _FakeRun()

    class _BestResult:
        fitness = (0.75,)
        pipeline_hash = "best-pipeline"

    def _fail_cap(*_args: object, **_kwargs: object) -> TextGenerationBenchmarkDataset:
        raise AssertionError("canonical generation benchmarks must not be capped")

    def _fake_evaluate_generation(**kwargs: object) -> list[OfficialTestEvaluation]:
        captured["official_count"] = len(list(kwargs["official_test_prompts"]))
        captured["official_test_prompts"] = list(kwargs["official_test_prompts"])
        captured["reference_sets"] = list(kwargs["official_test_reference_sets"])
        captured["metric_names"] = list(kwargs["metric_names"])
        return [
            _official_row(
                pipeline_hash="best-pipeline",
                evaluation_id="eval-1",
                official_test_metrics={expected_objectives[0]: 1.0},
            )
        ]

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "preflight_text_generation_finetune_runtime",
        lambda: {},
    )
    monkeypatch.setattr(
        common,
        "register_text_generation_finetune_wrappers",
        lambda: {"package": "hypergoal_transformers"},
    )
    monkeypatch.setattr(
        common,
        "resolve_transformers_search_surface",
        lambda **kwargs: _FakeResolvedSurface(kwargs["search_space"]),
    )
    monkeypatch.setattr(common, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        common, "select_best_result", lambda *_args, **_kwargs: _BestResult()
    )
    monkeypatch.setattr(common, "cap_text_generation_benchmark", _fail_cap)
    monkeypatch.setattr(
        common,
        "evaluate_generation_top_k_on_official_test",
        _fake_evaluate_generation,
    )
    monkeypatch.setattr(common, "write_official_test_progress", lambda **_kwargs: None)
    monkeypatch.setattr(
        common,
        "write_completed_benchmark_artifacts",
        lambda **_kwargs: None,
    )

    summary = common.run_text_generation_finetune_experiment(
        example_name=example_name,
        protocol_name=protocol_name,
        dataset_description=dataset_description,
        load_dataset=lambda: _benchmark_dataset(
            search_size=search_size,
            official_size=official_size,
        ),
        run_id=f"{protocol_name}-full",
        seed=42,
        canonical_search_space=True,
    )

    assert captured["search_count"] == search_size
    assert len(captured["search_targets"]) == search_size
    assert captured["official_count"] == official_size
    assert len(captured["official_test_prompts"]) == official_size
    assert captured["population_size"] == 4
    assert captured["max_generations"] == 8
    assert captured["objectives"] == expected_objectives
    assert captured["observables"] == expected_observables
    assert captured["metric_names"] == expected_metrics
    assert isinstance(captured["reference_sets"][0], tuple)
    search_space = captured["search_space"]
    assert search_space.include_tags == frozenset({"finetune"})
    assert search_space.exclude_tags == frozenset({"encoder-classifier"})
    assert summary["dataset_protocol"]["dataset_name"] == protocol_name
    assert summary["dataset_protocol"]["search_samples"] == search_size
    assert summary["dataset_protocol"]["official_test_samples"] == official_size
    assert summary["dataset_protocol"]["search_pool_cap"] is None
    assert summary["dataset_protocol"]["official_test_cap"] is None


def test_generation_official_test_evaluator_scores_tuple_references() -> None:
    class _Trained:
        def __init__(self) -> None:
            self.predict_inputs: list[str] = []

        def predict(self, *, X: object) -> list[str]:
            self.predict_inputs = list(cast(list[str], X))
            return ["answer alias", "no answer"]

    class _Candidate:
        pipeline_hash = "hash-1"
        pipeline_repr = "Pipeline(1)"
        generation = 2
        source = "base"
        evaluation_id = "eval-1"
        fitness = (0.5,)

        def __init__(self) -> None:
            self.refit_payload: tuple[list[str], list[str]] | None = None
            self.trained = _Trained()

        def refit(self, *, X: object, y: object) -> _Trained:
            self.refit_payload = (list(cast(list[str], X)), list(cast(list[str], y)))
            return self.trained

    class _Run:
        def __init__(self, candidate: _Candidate) -> None:
            self.candidate = candidate

        def top_k(self, k: int) -> list[_Candidate]:
            assert k == 1
            return [self.candidate]

    candidate = _Candidate()

    rows = common.evaluate_generation_top_k_on_official_test(
        run=_Run(candidate),
        search_prompts=["question a", "question b"],
        search_targets=["answer a", ""],
        official_test_prompts=["test a", "test b"],
        official_test_reference_sets=[("wrong", "answer alias"), ("no answer",)],
        objective_names=["squad_token_f1"],
        metric_names=["squad_token_f1", "squad_exact_match"],
        top_k=1,
    )

    assert candidate.refit_payload == (
        ["question a", "question b"],
        ["answer a", ""],
    )
    assert candidate.trained.predict_inputs == ["test a", "test b"]
    assert rows[0].official_test_metrics == {
        "squad_token_f1": 1.0,
        "squad_exact_match": 1.0,
    }


def test_run_text_generation_finetune_experiment_forwards_explicit_hyperpriors_and_llm(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            _ = input_types, output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            _ = X, y, objectives, observables
            captured["hyperpriors"] = run.hyperpriors
            captured["llm"] = run.llm

            class _FakeRun:
                def __init__(self) -> None:
                    self.results = [object()]
                    self.run_root = tmp_path / "run"
                    self.artifacts_root = self.run_root / "artifacts"
                    self.run_config_metadata = {
                        "logging": {"search_log_mode": "compact"}
                    }
                    self.success = True
                    self.termination_reason = "budget"
                    self.error_message = None
                    self.search_summary_path = self.run_root / "meta" / "summary.json"

                def load_search_summary(self) -> dict[str, object]:
                    return {
                        "schema_version": "v1",
                        "total_evaluated": 1,
                        "success_count": 1,
                        "error_count": 0,
                        "pareto_size": 1,
                    }

            return _FakeRun()

    class _BestResult:
        fitness = (0.75,)
        pipeline_hash = "best-pipeline"

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "preflight_text_generation_finetune_runtime",
        lambda: {},
    )
    monkeypatch.setattr(
        common,
        "register_text_generation_finetune_wrappers",
        lambda: {"package": "hypergoal_transformers"},
    )
    monkeypatch.setattr(
        common,
        "resolve_transformers_search_surface",
        lambda **kwargs: _FakeResolvedSurface(kwargs["search_space"]),
    )
    monkeypatch.setattr(common, "AutoML", _FakeAutoML)
    monkeypatch.setattr(
        common, "select_best_result", lambda *_args, **_kwargs: _BestResult()
    )
    monkeypatch.setattr(
        common,
        "evaluate_generation_top_k_on_official_test",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        common,
        "build_benchmark_summary_payload",
        lambda **kwargs: {"ok": True, "dataset_protocol": kwargs["dataset_protocol"]},
    )
    monkeypatch.setattr(common, "write_official_test_progress", lambda **_kwargs: None)
    monkeypatch.setattr(
        common,
        "write_completed_benchmark_artifacts",
        lambda **_kwargs: None,
    )

    llm_config = common.build_llm_run_config(
        dataset_description=SQUAD_V2_DATASET_DESCRIPTION
    )
    summary = common.run_text_generation_finetune_experiment(
        example_name="squad_v2_experiment_hyperpriors_hierarchical",
        protocol_name="squad-v2",
        dataset_description=SQUAD_V2_DATASET_DESCRIPTION,
        load_dataset=lambda: _benchmark_dataset(search_size=64, official_size=32),
        run_id="squad-hierarchical-test",
        seed=43,
        hyperpriors=common.HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=llm_config,
    )

    assert summary["ok"] is True
    hyperpriors = captured["hyperpriors"]
    assert hyperpriors.enabled is True
    assert hyperpriors.strategy == "hierarchical"
    assert hyperpriors.backend == "llm"
    assert captured["llm"] is llm_config


def test_text_generation_example_marks_official_test_status_failed_when_post_training_crashes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    partial_row = _official_row(
        pipeline_hash="pipeline-1",
        evaluation_id="eval-001",
        official_test_metrics={"rouge_lsum_f1": 0.81, "rouge1_f1": 0.83},
    )

    def _evaluate_top_k_on_official_test(
        **kwargs: object,
    ) -> list[OfficialTestEvaluation]:
        on_row_evaluated = kwargs.get("on_row_evaluated")
        if callable(on_row_evaluated):
            on_row_evaluated(partial_row, [partial_row])
        raise RuntimeError("simulated generation official-test crash")

    run_root = _install_fake_text_generation_run(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        evaluate_top_k_impl=_evaluate_top_k_on_official_test,
    )

    with pytest.raises(RuntimeError, match="simulated generation official-test crash"):
        common.run_text_generation_finetune_experiment(
            example_name="xsum_experiment_no_hyperpriors",
            protocol_name="xsum",
            dataset_description=XSUM_DATASET_DESCRIPTION,
            load_dataset=lambda: _benchmark_dataset(search_size=8, official_size=4),
            run_id="xsum-official-failure",
            seed=42,
            canonical_search_space=True,
        )

    status_payload = _read_json(run_root / "official_test_status.json")
    results_payload = _read_json(run_root / "official_test_results.json")
    assert status_payload["status"] == "failed"
    assert status_payload["completed_count"] == 1
    assert status_payload["error"] == "simulated generation official-test crash"
    assert results_payload["status"] == "failed"
    assert results_payload["completed_count"] == 1
    assert len(cast(list[object], results_payload["leaderboard"])) == 1
    assert (run_root / "official_test_leaderboard.csv").exists() is False
    assert (run_root / "summary.json").exists() is False


def test_text_generation_example_rejects_empty_official_test_rows_explicitly(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_root = _install_fake_text_generation_run(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        evaluate_top_k_impl=lambda **_kwargs: [],
    )

    with pytest.raises(
        ValueError, match="Official-test evaluation produced zero ranked rows."
    ):
        common.run_text_generation_finetune_experiment(
            example_name="xsum_experiment_no_hyperpriors",
            protocol_name="xsum",
            dataset_description=XSUM_DATASET_DESCRIPTION,
            load_dataset=lambda: _benchmark_dataset(search_size=8, official_size=4),
            run_id="xsum-official-empty",
            seed=42,
            canonical_search_space=True,
        )

    status_payload = _read_json(run_root / "official_test_status.json")
    results_payload = _read_json(run_root / "official_test_results.json")
    assert status_payload["status"] == "failed"
    assert status_payload["completed_count"] == 0
    assert (
        status_payload["error"] == "Official-test evaluation produced zero ranked rows."
    )
    assert results_payload["status"] == "failed"
    assert results_payload["completed_count"] == 0
    assert cast(list[object], results_payload["leaderboard"]) == []
    assert (run_root / "official_test_leaderboard.csv").exists() is False
    assert (run_root / "summary.json").exists() is False


def test_cap_text_generation_benchmark_is_deterministic() -> None:
    dataset = _benchmark_dataset(search_size=10, official_size=6)

    first = common.cap_text_generation_benchmark(
        dataset,
        search_pool_cap=4,
        official_test_cap=3,
    )
    second = common.cap_text_generation_benchmark(
        dataset,
        search_pool_cap=4,
        official_test_cap=3,
    )

    assert first.search_prompts == second.search_prompts
    assert first.official_test_prompts == second.official_test_prompts


def test_text_generation_operating_point_matches_benchmark_contract() -> None:
    assert common.SEARCH_TIMEOUT_S == 72_000.0
    assert common.OFFICIAL_TEST_TOP_K == 1
    assert (
        common.resolve_text_generation_protocol("cnn-dailymail").evaluation_timeout_s
        == 3_600.0
    )
    assert (
        common.resolve_text_generation_protocol("xsum").evaluation_timeout_s == 5_400.0
    )
    assert (
        common.resolve_text_generation_protocol("e2e-nlg").evaluation_timeout_s
        == 2_700.0
    )
    assert (
        common.resolve_text_generation_protocol("squad-v2").evaluation_timeout_s
        == 3_600.0
    )


def test_task_examples_forward_expected_dataset_metadata(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    def _fake_run_text_generation_finetune_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.append(dict(kwargs))
        return {"ok": True}

    monkeypatch.setattr(
        cnn_dailymail_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        xsum_no_hp_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        xsum_heuristic_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        xsum_llm_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        xsum_hierarchical_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        e2e_nlg_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        squad_v2_no_hp_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        squad_v2_heuristic_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        squad_v2_llm_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )
    monkeypatch.setattr(
        squad_v2_hierarchical_module,
        "run_text_generation_finetune_experiment",
        _fake_run_text_generation_finetune_experiment,
    )

    assert cnn_dailymail_module.run_example(run_id="cnn") == {"ok": True}
    assert xsum_no_hp_module.run_example(run_id="xsum-no-hp") == {"ok": True}
    assert xsum_heuristic_module.run_example(run_id="xsum-heuristic") == {"ok": True}
    assert xsum_llm_module.run_example(run_id="xsum-llm") == {"ok": True}
    assert xsum_hierarchical_module.run_example(run_id="xsum-hierarchical") == {
        "ok": True
    }
    assert e2e_nlg_module.run_example(run_id="e2e") == {"ok": True}
    assert squad_v2_no_hp_module.run_example(run_id="squad-no-hp") == {"ok": True}
    assert squad_v2_heuristic_module.run_example(run_id="squad-heuristic") == {
        "ok": True
    }
    assert squad_v2_llm_module.run_example(run_id="squad-llm") == {"ok": True}
    assert squad_v2_hierarchical_module.run_example(run_id="squad-hierarchical") == {
        "ok": True
    }

    assert captured == [
        {
            "example_name": "cnn_dailymail_experiment_finetune",
            "protocol_name": "cnn-dailymail",
            "dataset_description": CNN_DAILYMAIL_DATASET_DESCRIPTION,
            "load_dataset": cnn_dailymail_module.load_cnn_dailymail_benchmark,
            "run_id": "cnn",
            "seed": common.DEFAULT_SEED,
        },
        {
            "example_name": "xsum_experiment_no_hyperpriors",
            "protocol_name": "xsum",
            "dataset_description": XSUM_DATASET_DESCRIPTION,
            "load_dataset": xsum_no_hp_module.load_xsum_benchmark,
            "run_id": "xsum-no-hp",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.NO_HYPERPRIORS_RUN_CONFIG,
            "canonical_search_space": True,
        },
        {
            "example_name": "xsum_experiment_hyperpriors_heuristic",
            "protocol_name": "xsum",
            "dataset_description": XSUM_DATASET_DESCRIPTION,
            "load_dataset": xsum_heuristic_module.load_xsum_benchmark,
            "run_id": "xsum-heuristic",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.HEURISTIC_HYPERPRIORS_RUN_CONFIG,
            "canonical_search_space": True,
        },
        {
            "example_name": "xsum_experiment_hyperpriors_llm",
            "protocol_name": "xsum",
            "dataset_description": XSUM_DATASET_DESCRIPTION,
            "load_dataset": xsum_llm_module.load_xsum_benchmark,
            "run_id": "xsum-llm",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.LLM_HYPERPRIORS_RUN_CONFIG,
            "llm": common.build_llm_run_config(
                dataset_description=XSUM_DATASET_DESCRIPTION
            ),
            "canonical_search_space": True,
        },
        {
            "example_name": "xsum_experiment_hyperpriors_hierarchical",
            "protocol_name": "xsum",
            "dataset_description": XSUM_DATASET_DESCRIPTION,
            "load_dataset": xsum_hierarchical_module.load_xsum_benchmark,
            "run_id": "xsum-hierarchical",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
            "llm": common.build_llm_run_config(
                dataset_description=XSUM_DATASET_DESCRIPTION
            ),
            "canonical_search_space": True,
        },
        {
            "example_name": "e2e_nlg_experiment_finetune",
            "protocol_name": "e2e-nlg",
            "dataset_description": E2E_NLG_DATASET_DESCRIPTION,
            "load_dataset": e2e_nlg_module.load_e2e_nlg_benchmark,
            "run_id": "e2e",
            "seed": common.DEFAULT_SEED,
        },
        {
            "example_name": "squad_v2_experiment_no_hyperpriors",
            "protocol_name": "squad-v2",
            "dataset_description": SQUAD_V2_DATASET_DESCRIPTION,
            "load_dataset": squad_v2_no_hp_module.load_squad_v2_benchmark,
            "run_id": "squad-no-hp",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.NO_HYPERPRIORS_RUN_CONFIG,
            "canonical_search_space": True,
        },
        {
            "example_name": "squad_v2_experiment_hyperpriors_heuristic",
            "protocol_name": "squad-v2",
            "dataset_description": SQUAD_V2_DATASET_DESCRIPTION,
            "load_dataset": squad_v2_heuristic_module.load_squad_v2_benchmark,
            "run_id": "squad-heuristic",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.HEURISTIC_HYPERPRIORS_RUN_CONFIG,
            "canonical_search_space": True,
        },
        {
            "example_name": "squad_v2_experiment_hyperpriors_llm",
            "protocol_name": "squad-v2",
            "dataset_description": SQUAD_V2_DATASET_DESCRIPTION,
            "load_dataset": squad_v2_llm_module.load_squad_v2_benchmark,
            "run_id": "squad-llm",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.LLM_HYPERPRIORS_RUN_CONFIG,
            "llm": common.build_llm_run_config(
                dataset_description=SQUAD_V2_DATASET_DESCRIPTION
            ),
            "canonical_search_space": True,
        },
        {
            "example_name": "squad_v2_experiment_hyperpriors_hierarchical",
            "protocol_name": "squad-v2",
            "dataset_description": SQUAD_V2_DATASET_DESCRIPTION,
            "load_dataset": squad_v2_hierarchical_module.load_squad_v2_benchmark,
            "run_id": "squad-hierarchical",
            "seed": common.DEFAULT_SEED,
            "hyperpriors": common.HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
            "llm": common.build_llm_run_config(
                dataset_description=SQUAD_V2_DATASET_DESCRIPTION
            ),
            "canonical_search_space": True,
        },
    ]
