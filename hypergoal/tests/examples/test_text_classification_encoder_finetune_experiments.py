from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")
    datasets_stub.Dataset = type("Dataset", (), {})
    datasets_stub.DatasetDict = dict
    datasets_stub.load_dataset = lambda *args, **kwargs: None
    sys.modules["datasets"] = datasets_stub

from hypergoal.api import SearchSpace
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.registry import AlgorithmEntry
from hypergoal.examples.ag_news_data import AG_NEWS_DATASET_DESCRIPTION
from hypergoal.examples.experiments import (
    ag_news_encoder_finetune_hyperpriors_hierarchical as ag_news_hierarchical_module,
)
from hypergoal.examples.experiments import (
    imdb_encoder_finetune_hyperpriors_llm as imdb_llm_module,
)
from hypergoal.examples.experiments import (
    liar_encoder_finetune_no_hyperpriors as liar_no_hp_module,
)
from hypergoal.examples.experiments import (
    sst2_encoder_finetune_hyperpriors_heuristic as sst2_heuristic_module,
)
from hypergoal.examples.experiments import (
    text_classification_encoder_finetune_experiment_common as common,
)
from hypergoal.examples.imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION
from hypergoal.examples.liar_data import LIAR_DATASET_DESCRIPTION
from hypergoal.examples.sst2_data import SST2_DATASET_DESCRIPTION
from hypergoal.examples.text_classification_data import (
    TextClassificationBenchmarkDataset,
)
from hypergoal.types import Document, Sentence, Seq, VectorCategorical


class _DummyEncoderFull(AlgorithmBase):
    def run(self, x: Seq[Sentence]) -> VectorCategorical:
        return []


class _DummyEncoderLoRA(AlgorithmBase):
    def run(self, x: Seq[Sentence]) -> VectorCategorical:
        return []


class _DummySeq2SeqFineTune(AlgorithmBase):
    def run(self, x: Seq[Sentence]) -> Seq[str]:
        return []


class _DummyEncoderBaseModel(AlgorithmBase):
    family = "encoder-embedding"
    model_name = "dummy-encoder"
    parameter_count = 123_456

    def run(self, x: Seq[Sentence]) -> Seq[float]:
        return []


class _DummyGenerationBaseModel(AlgorithmBase):
    family = "decoder-only"
    model_name = "dummy-decoder"
    parameter_count = 654_321

    def run(self, x: Seq[Sentence]) -> Seq[str]:
        return []


class _FakeResolvedSurface:
    def __init__(self, search_space: SearchSpace) -> None:
        self.search_space = search_space

    def summary_payload(self) -> dict[str, object]:
        return {
            "wrapper_inventory": [{"algorithm_name": "HFTextClassifierFineTuneFull"}],
            "base_model_inventory": [{"algorithm_name": "DummyEncoderBaseModel"}],
            "selector_tags": {
                "wrapper_include_tags": ["encoder-classifier", "finetune"],
                "base_model_include_tags": ["classification-base-model"],
                "base_model_exclude_tags": ["finetune"],
            },
            "contrib_provenance": {"package": "hypergoal_transformers"},
        }


def _benchmark_dataset() -> TextClassificationBenchmarkDataset:
    return TextClassificationBenchmarkDataset(
        search_texts=["alpha", "beta", "gamma", "delta"],
        search_labels=["pos", "neg", "pos", "neg"],
        official_test_texts=["omega", "sigma"],
        official_test_labels=["neg", "pos"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )


def test_build_text_classification_encoder_finetune_search_space_excludes_non_classifier_wrappers() -> (
    None
):
    registry = {
        "DummyEncoderFull": AlgorithmEntry(
            cls=_DummyEncoderFull,
            name="DummyEncoderFull",
            tags=frozenset({"encoder-classifier", "finetune"}),
        ),
        "DummyEncoderLoRA": AlgorithmEntry(
            cls=_DummyEncoderLoRA,
            name="DummyEncoderLoRA",
            tags=frozenset({"encoder-classifier", "finetune", "lora"}),
        ),
        "DummySeq2SeqFineTune": AlgorithmEntry(
            cls=_DummySeq2SeqFineTune,
            name="DummySeq2SeqFineTune",
            tags=frozenset({"finetune", "text-generation"}),
        ),
    }

    space = common.build_text_classification_encoder_finetune_search_space()
    algorithms, metadata = space.resolve(registry=registry)

    assert algorithms == [_DummyEncoderFull, _DummyEncoderLoRA]
    assert metadata["include_tags"] == ["encoder-classifier", "finetune"]
    assert metadata["exclude_tags"] == [
        "text-generation",
        "text-generation-conditional",
    ]


def test_build_text_classification_encoder_base_model_space_resolves_semantic_base_models() -> (
    None
):
    registry = {
        "DummyEncoderBaseModel": AlgorithmEntry(
            cls=_DummyEncoderBaseModel,
            name="DummyEncoderBaseModel",
            tags=frozenset({"classification-base-model", "encoder-embedding"}),
        ),
        "DummyGenerationBaseModel": AlgorithmEntry(
            cls=_DummyGenerationBaseModel,
            name="DummyGenerationBaseModel",
            tags=frozenset({"generation-base-model"}),
        ),
        "DummyEncoderFull": AlgorithmEntry(
            cls=_DummyEncoderFull,
            name="DummyEncoderFull",
            tags=frozenset({"classification-base-model", "finetune"}),
        ),
    }

    space = common.build_text_classification_encoder_base_model_space()
    algorithms, metadata = space.resolve(registry=registry)

    assert algorithms == [_DummyEncoderBaseModel]
    assert metadata["include_tags"] == ["classification-base-model"]
    assert metadata["exclude_tags"] == ["finetune"]


def test_run_text_classification_encoder_finetune_experiment_records_search_surface_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            captured["input_types"] = input_types
            captured["output_type"] = output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            captured["search_texts"] = list(X)
            captured["search_labels"] = list(y)
            captured["objectives"] = list(objectives)
            captured["observables"] = list(observables)
            captured["search_space"] = run.search.search_space
            captured["search_timeout_s"] = run.search.search_timeout_s
            captured["evaluation_timeout_s"] = run.evaluation.evaluation_timeout_s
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
                        "total_evaluated": 2,
                        "success_count": 2,
                        "error_count": 0,
                        "pareto_size": 1,
                    }

            return _FakeRun()

    class _BestResult:
        fitness = (0.82,)
        pipeline_hash = "best-encoder-pipeline"

    def _fake_evaluate_top_k_on_official_test(**kwargs: object) -> list[object]:
        captured["official_test_texts"] = list(kwargs["X_test"])
        captured["official_test_labels"] = list(kwargs["y_test"])
        captured["metric_names"] = list(kwargs["metric_names"])
        captured["official_test_top_k"] = kwargs["top_k"]
        return []

    def _fake_build_benchmark_summary_payload(**kwargs: object) -> dict[str, object]:
        captured["summary_payload"] = kwargs
        return {"ok": True, "dataset_protocol": kwargs["dataset_protocol"]}

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "register_transformers_finetune_wrappers",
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
        "evaluate_top_k_on_official_test",
        _fake_evaluate_top_k_on_official_test,
    )
    monkeypatch.setattr(
        common, "build_benchmark_summary_payload", _fake_build_benchmark_summary_payload
    )
    monkeypatch.setattr(common, "write_official_test_progress", lambda **_kwargs: None)
    monkeypatch.setattr(
        common, "write_completed_benchmark_artifacts", lambda **_kwargs: None
    )

    summary = common.run_text_classification_encoder_finetune_experiment(
        example_name="sst2_encoder_finetune_experiment_hyperpriors_heuristic",
        dataset_name="sst2",
        dataset_description=SST2_DATASET_DESCRIPTION,
        load_dataset=_benchmark_dataset,
        run_id="sst2-encoder-test",
        seed=52,
        hyperpriors=common.HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    )

    assert summary["ok"] is True
    assert captured["input_types"] == [Seq[Document]]
    assert captured["output_type"] is VectorCategorical
    assert captured["search_texts"] == ["alpha", "beta", "gamma", "delta"]
    assert captured["official_test_texts"] == ["omega", "sigma"]
    assert captured["metric_names"] == list(
        dict.fromkeys([*common.OBJECTIVES, *common.OBSERVABLES])
    )
    assert captured["official_test_top_k"] == 1
    assert captured["search_timeout_s"] == common.SST2_SEARCH_TIMEOUT_S
    assert captured["evaluation_timeout_s"] == common.SST2_EVALUATION_TIMEOUT_S
    search_space = captured["search_space"]
    assert search_space.include_tags == frozenset({"encoder-classifier", "finetune"})
    assert search_space.exclude_tags == frozenset(
        {"text-generation", "text-generation-conditional"}
    )
    assert summary["search_space_inventory"]["wrapper_inventory"] == [
        {"algorithm_name": "HFTextClassifierFineTuneFull"}
    ]
    assert summary["search_space_inventory"]["base_model_inventory"] == [
        {"algorithm_name": "DummyEncoderBaseModel"}
    ]
    assert (
        captured["summary_payload"]["search_timeout_s"]
        == common.SST2_SEARCH_TIMEOUT_S
    )
    assert (
        captured["summary_payload"]["evaluation_timeout_s"]
        == common.SST2_EVALUATION_TIMEOUT_S
    )


def test_text_classification_encoder_finetune_protocol_matches_budget_contract() -> None:
    assert common.EVALUATION_MODE == "holdout"
    assert common.TEST_SIZE == 0.2
    assert common.STRATIFY is True
    assert common.OFFICIAL_TEST_TOP_K == 1
    assert common.MAX_GENERATIONS == 12
    assert common.resolve_text_classification_encoder_protocol(
        "sst2"
    ).search_timeout_s == 21_600.0
    assert common.resolve_text_classification_encoder_protocol(
        "sst2"
    ).evaluation_timeout_s == 2_100.0
    assert common.resolve_text_classification_encoder_protocol(
        "imdb"
    ).search_timeout_s == 25_200.0
    assert common.resolve_text_classification_encoder_protocol(
        "imdb"
    ).evaluation_timeout_s == 2_100.0
    assert common.resolve_text_classification_encoder_protocol(
        "ag-news"
    ).search_timeout_s == 28_800.0
    assert common.resolve_text_classification_encoder_protocol(
        "ag-news"
    ).evaluation_timeout_s == 2_400.0
    assert common.resolve_text_classification_encoder_protocol(
        "liar"
    ).search_timeout_s == 14_400.0
    assert common.resolve_text_classification_encoder_protocol(
        "liar"
    ).evaluation_timeout_s == 1_500.0


@pytest.mark.parametrize(
    (
        "module",
        "example_name",
        "dataset_name",
        "dataset_description",
        "expected_hyperpriors",
        "expect_llm",
    ),
    [
        (
            sst2_heuristic_module,
            "sst2_encoder_finetune_experiment_hyperpriors_heuristic",
            "sst2",
            SST2_DATASET_DESCRIPTION,
            common.HEURISTIC_HYPERPRIORS_RUN_CONFIG,
            False,
        ),
        (
            imdb_llm_module,
            "imdb_encoder_finetune_experiment_hyperpriors_llm",
            "imdb",
            IMDB_SENTIMENT_DATASET_DESCRIPTION,
            common.LLM_HYPERPRIORS_RUN_CONFIG,
            True,
        ),
        (
            ag_news_hierarchical_module,
            "ag_news_encoder_finetune_experiment_hyperpriors_hierarchical",
            "ag-news",
            AG_NEWS_DATASET_DESCRIPTION,
            common.HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
            True,
        ),
        (
            liar_no_hp_module,
            "liar_encoder_finetune_experiment_no_hyperpriors",
            "liar",
            LIAR_DATASET_DESCRIPTION,
            None,
            False,
        ),
    ],
)
def test_encoder_finetune_example_modules_forward_expected_metadata(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    example_name: str,
    dataset_name: str,
    dataset_description: str,
    expected_hyperpriors: object | None,
    expect_llm: bool,
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_text_classification_encoder_finetune_experiment(
        **kwargs: object,
    ) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        module,
        "run_text_classification_encoder_finetune_experiment",
        _fake_run_text_classification_encoder_finetune_experiment,
    )

    assert module.run_example(run_id=f"{dataset_name}-encoder-test") == {"ok": True}
    assert captured["example_name"] == example_name
    assert captured["dataset_name"] == dataset_name
    assert captured["dataset_description"] == dataset_description
    assert captured["run_id"] == f"{dataset_name}-encoder-test"
    assert captured["seed"] == common.DEFAULT_SEED
    if expected_hyperpriors is None:
        assert "hyperpriors" not in captured or captured["hyperpriors"].enabled is False
    else:
        assert captured["hyperpriors"] == expected_hyperpriors
    if expect_llm:
        assert captured["llm"] == common.build_llm_run_config(
            dataset_description=dataset_description
        )
    else:
        assert "llm" not in captured
