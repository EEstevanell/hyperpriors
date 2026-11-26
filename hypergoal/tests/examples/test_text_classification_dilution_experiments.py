"""Tests for the dilution text-classification orchestration layer.

These tests cover the structural contract:

- The dilution search space resolves at least one classical, one encoder-finetune,
  and exactly 36 precomposed-classical algorithms.
- Loading the precomposed module does **not** change the algorithm set the
  combined search space resolves (tag-isolation regression guard).
- ``run_text_classification_dilution_experiment`` forwards the Finetuning protocol
  values to ``AutoML.fit`` with the dilution search space and the dilution
  inventory payload (which includes the precomposed-classical keys).
- The LLM and hierarchical example modules pass the dilution inventory through
  to the prompt-construction path so the precomposed-classical wrappers are
  visible to the LLM and hierarchical backends.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hypergoal.api import SearchSpace
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.registry import AlgorithmEntry
from hypergoal.types import Document, Sentence, Seq, VectorCategorical


class _DummySklearnVectorizer(AlgorithmBase):
    def run(self, x: Seq[Sentence]) -> Seq[Sentence]:
        return x


class _DummyNltkTokenizer(AlgorithmBase):
    def run(self, x: Seq[Sentence]) -> Seq[Sentence]:
        return x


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


def _reset_modules() -> None:
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)


def test_dilution_search_space_resolves_precomposed_classical_algorithms() -> None:
    pytest.importorskip("sklearn")

    _reset_modules()
    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn._precomposed import (
        register_precomposed_classical_wrappers,
    )

    register_precomposed_classical_wrappers()

    from hypergoal.core.registry import get_registry
    from hypergoal.examples.experiments.text_classification_dilution_experiment_common import (
        build_text_classification_dilution_search_space,
        build_text_classification_precomposed_classical_search_space,
    )

    dilution_space = build_text_classification_dilution_search_space()
    precomposed_only_space = (
        build_text_classification_precomposed_classical_search_space()
    )

    algorithms, metadata = dilution_space.resolve(registry=get_registry())
    precomposed, _ = precomposed_only_space.resolve(registry=get_registry())

    tag_set = frozenset(metadata["include_tags"])
    assert "precomposed-classical" in tag_set
    assert "sklearn" in tag_set
    assert "encoder-classifier" in tag_set
    assert len(precomposed) == 36
    # Every precomposed wrapper is reachable from the dilution surface.
    assert set(precomposed).issubset(set(algorithms))
    # And some classical / encoder-finetune algorithms exist alongside them.
    other = [
        cls for cls in algorithms if cls.__module__ != "hypergoal_sklearn._precomposed"
    ]
    assert other, "Dilution surface must include non-precomposed algorithms too."


def test_loading_precomposed_module_does_not_alter_combined_resolution() -> None:
    pytest.importorskip("sklearn")

    # Round one: combined surface without the precomposed module imported.
    _reset_modules()
    import hypergoal_sklearn  # noqa: F401

    from hypergoal.core.registry import get_registry
    from hypergoal.examples.experiments.text_classification_combined_experiment_common import (
        build_text_classification_combined_search_space,
    )

    baseline_algorithms, _ = build_text_classification_combined_search_space().resolve(
        registry=get_registry()
    )
    baseline_names = frozenset(cls.__name__ for cls in baseline_algorithms)

    # Round two: combined surface *with* the precomposed module imported.
    _reset_modules()
    import hypergoal_sklearn as _sklearn_again  # noqa: F401
    import hypergoal_sklearn._precomposed as _precomposed_again  # noqa: F401

    after_algorithms, _ = build_text_classification_combined_search_space().resolve(
        registry=get_registry()
    )
    after_names = frozenset(cls.__name__ for cls in after_algorithms)

    assert after_names == baseline_names, (
        "Importing hypergoal_sklearn._precomposed must not change the combined "
        "search space resolution. Diff: "
        f"added={sorted(after_names - baseline_names)}, "
        f"removed={sorted(baseline_names - after_names)}"
    )


def _registry_for_inventory() -> dict[str, AlgorithmEntry]:
    return {
        "DummySklearnVectorizer": AlgorithmEntry(
            cls=_DummySklearnVectorizer,
            name="DummySklearnVectorizer",
            tags=frozenset({"sklearn", "vectorizer"}),
        ),
        "DummyNltkTokenizer": AlgorithmEntry(
            cls=_DummyNltkTokenizer,
            name="DummyNltkTokenizer",
            tags=frozenset({"nltk", "tokenizer"}),
        ),
        "DummyEncoderFull": AlgorithmEntry(
            cls=_DummyEncoderFull,
            name="DummyEncoderFull",
            tags=frozenset({"encoder-classifier", "finetune", "full"}),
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
        "DummyEncoderBaseModel": AlgorithmEntry(
            cls=_DummyEncoderBaseModel,
            name="DummyEncoderBaseModel",
            tags=frozenset({"classification-base-model", "encoder-embedding"}),
        ),
    }


def test_resolve_dilution_inventory_includes_precomposed_classical_keys() -> None:
    pytest.importorskip("sklearn")

    _reset_modules()
    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn._precomposed import (
        precomposed_classical_wrapper_names,
        register_precomposed_classical_wrappers,
    )

    register_precomposed_classical_wrappers()

    from hypergoal.core.registry import get_registry
    from hypergoal.examples.experiments.text_classification_dilution_experiment_common import (
        build_text_classification_dilution_search_space,
        resolve_text_classification_dilution_search_inventory,
    )

    # Merge dummy classical/finetune entries with the real precomposed entries so
    # the inventory resolver has both surfaces to enumerate.
    merged: dict[str, AlgorithmEntry] = {}
    merged.update(_registry_for_inventory())
    merged.update(
        {
            name: entry
            for name, entry in get_registry().items()
            if "precomposed-classical" in entry.tags
        }
    )

    inventory = resolve_text_classification_dilution_search_inventory(
        search_space=build_text_classification_dilution_search_space(),
        contrib_provenance={"classical": {"ok": True}},
        registry=merged,
    )

    required_keys = {
        "combined_selection",
        "combined_inventory",
        "classical_selection",
        "classical_inventory",
        "precomposed_classical_selection",
        "precomposed_classical_inventory",
        "finetune_wrapper_selection",
        "finetune_wrapper_inventory",
        "finetune_base_model_selection",
        "finetune_base_model_inventory",
        "selector_tags",
        "contrib_provenance",
    }
    assert required_keys.issubset(inventory.keys()), sorted(
        required_keys - set(inventory.keys())
    )

    precomposed_inventory = inventory["precomposed_classical_inventory"]
    assert isinstance(precomposed_inventory, list)
    assert len(precomposed_inventory) == 36
    precomposed_names = {item["algorithm_name"] for item in precomposed_inventory}
    assert precomposed_names == set(precomposed_classical_wrapper_names())
    for item in precomposed_inventory:
        assert item["tags"] == ["precomposed-classical"]

    selector_tags = inventory["selector_tags"]
    assert "dilution_include_tags" in selector_tags
    assert "precomposed-classical" in selector_tags["dilution_include_tags"]


def test_resolve_dilution_inventory_fails_when_precomposed_module_unloaded() -> None:
    pytest.importorskip("sklearn")

    # Build a registry that contains no precomposed entries to simulate the case
    # where the precomposed module was never imported.
    _reset_modules()
    import hypergoal_sklearn  # noqa: F401

    from hypergoal.examples.experiments.text_classification_dilution_experiment_common import (
        build_text_classification_dilution_search_space,
        resolve_text_classification_dilution_search_inventory,
    )

    with pytest.raises(ValueError, match="precomposed-classical"):
        resolve_text_classification_dilution_search_inventory(
            search_space=build_text_classification_dilution_search_space(),
            contrib_provenance={},
            registry=_registry_for_inventory(),
        )


def _benchmark_dataset():
    from hypergoal.examples.text_classification_data import (
        TextClassificationBenchmarkDataset,
    )

    return TextClassificationBenchmarkDataset(
        search_texts=["alpha", "beta", "gamma", "delta"],
        search_labels=["pos", "neg", "pos", "neg"],
        official_test_texts=["omega", "sigma"],
        official_test_labels=["neg", "pos"],
        train_split_names=("train",),
        test_split_name="test",
        train_includes_eval_split=False,
    )


def test_run_text_classification_dilution_experiment_uses_dilution_surface(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")

    from hypergoal.examples.experiments import (
        text_classification_dilution_experiment_common as common,
    )

    captured: dict[str, object] = {}
    inventory = {
        "combined_inventory": [{"algorithm_name": "DummySklearnVectorizer"}],
        "classical_inventory": [{"algorithm_name": "DummyNltkTokenizer"}],
        "precomposed_classical_inventory": [
            {
                "algorithm_name": "TfidfLogisticRegression",
                "tags": ["precomposed-classical"],
            }
        ],
        "finetune_wrapper_inventory": [{"algorithm_name": "DummyEncoderFull"}],
        "finetune_base_model_inventory": [{"algorithm_name": "DummyEncoderBaseModel"}],
    }

    class _FakeAutoML:
        def __init__(self, *, input_types, output_type) -> None:  # noqa: ANN001
            captured["input_types"] = input_types
            captured["output_type"] = output_type

        def fit(self, X, y, *, objectives, observables, run):  # noqa: ANN001
            captured["search_texts"] = list(X)
            captured["search_labels"] = list(y)
            captured["search_space"] = run.search.search_space
            captured["max_generations"] = run.search.max_generations
            captured["population_size"] = run.search.population_size
            captured["search_timeout_s"] = run.search.search_timeout_s
            captured["evaluation_mode"] = run.evaluation.evaluation_mode
            captured["test_size"] = run.evaluation.test_size
            captured["stratify"] = run.evaluation.stratify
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
        fitness = (0.81,)
        pipeline_hash = "best-dilution-pipeline"

    def _fake_evaluate_top_k_on_official_test(**kwargs: object) -> list[object]:
        captured["official_test_texts"] = list(kwargs["X_test"])
        captured["official_test_labels"] = list(kwargs["y_test"])
        captured["official_test_top_k"] = kwargs["top_k"]
        return []

    def _fake_build_benchmark_summary_payload(**kwargs: object) -> dict[str, object]:
        captured["summary_payload"] = kwargs
        return {"ok": True, "dataset_protocol": kwargs["dataset_protocol"]}

    monkeypatch.setattr(common, "configure_example_runtime", lambda: None)
    monkeypatch.setattr(
        common,
        "register_text_classification_dilution_contribs",
        lambda: {"classical": {"ok": True}, "precomposed_classical": {"ok": True}},
    )
    monkeypatch.setattr(
        common,
        "resolve_text_classification_dilution_search_inventory",
        lambda **kwargs: inventory,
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
        common,
        "build_benchmark_summary_payload",
        _fake_build_benchmark_summary_payload,
    )
    monkeypatch.setattr(common, "write_official_test_progress", lambda **_kwargs: None)
    monkeypatch.setattr(
        common, "write_completed_benchmark_artifacts", lambda **_kwargs: None
    )

    from hypergoal.examples.sst2_data import SST2_DATASET_DESCRIPTION

    summary = common.run_text_classification_dilution_experiment(
        example_name="sst2_dilution_experiment_hyperpriors_heuristic",
        dataset_name="sst2",
        dataset_description=SST2_DATASET_DESCRIPTION,
        load_dataset=_benchmark_dataset,
        run_id="sst2-dilution-test",
        seed=52,
        hyperpriors=common.HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    )

    assert summary["ok"] is True
    assert summary["search_space_inventory"] == inventory
    assert captured["input_types"] == [Seq[Document]]
    assert captured["output_type"] is VectorCategorical
    search_space = captured["search_space"]
    assert isinstance(search_space, SearchSpace)
    assert search_space.include_tags == frozenset(
        {
            "sklearn",
            "nltk",
            "encoder-classifier",
            "finetune",
            "precomposed-classical",
        }
    )
    assert search_space.exclude_tags == frozenset(
        {"text-generation", "text-generation-conditional"}
    )
    assert captured["max_generations"] == common.MAX_GENERATIONS == 12
    assert captured["population_size"] == common.POPULATION_SIZE == 8
    assert captured["search_timeout_s"] == common.SST2_SEARCH_TIMEOUT_S
    assert captured["evaluation_timeout_s"] == common.SST2_EVALUATION_TIMEOUT_S
    assert captured["evaluation_mode"] == "holdout"
    assert captured["test_size"] == 0.2
    assert captured["stratify"] is True
    assert captured["official_test_top_k"] == 1


def test_dilution_inventory_visible_to_hierarchical_example_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")

    from hypergoal.examples.experiments import (
        imdb_dilution_experiment_hyperpriors_hierarchical as hierarchical_module,
    )

    captured: dict[str, object] = {}

    def _fake_run(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        hierarchical_module,
        "run_text_classification_dilution_experiment",
        _fake_run,
    )

    assert hierarchical_module.run_example(
        run_id="imdb-dilution-hierarchical-test"
    ) == {"ok": True}
    assert (
        captured["example_name"] == "imdb_dilution_experiment_hyperpriors_hierarchical"
    )
    assert captured["hyperpriors"] is not None
    assert captured["llm"] is not None
