from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Final
import warnings

import pytest

from hypergoal.metrics import metric
from hypergoal.observability.search_runtime.model_graph import (
    MODEL_GRAPH_SCHEMA_VERSION,
    build_model_graph_filenames,
)
from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelDriftSummary,
    ModelUpdateRecord,
)
from hypergoal.observability import ModelProbabilitiesArtifactObserver
from hypergoal.types import MatrixContinuousDense, Target, Vector


@metric(maximize=True)
def hg_test_input_metric(x: Vector) -> float:
    _ = x
    return 0.0


@metric(maximize=True)
def hg_test_supervised_metric(y_ref: Target[Vector], y_pred: Vector) -> float:
    _ = y_ref, y_pred
    return 0.0


@metric(maximize=True)
def hg_test_observable_metric(x: Vector) -> float:
    _ = x
    return 0.0


OBJECTIVES: Final = (hg_test_input_metric,)


def test_prepare_single_input_unsupervised_positional_normalizes_to_arrow() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    run = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    assert set(run.data.schema.fields) == {"input"}
    assert run.data.schema.fields["input"].semantic_type is Vector
    assert run.data.column_names == ["input"]
    assert list(run.data.column("input")) == [1, 2, 3]
    assert [spec.name for spec in run.objectives] == ["hg_test_input_metric"]

    by_name = automl.prepare([1, 2, 3], objectives=["hg_test_input_metric"])
    assert [spec.name for spec in by_name.objectives] == ["hg_test_input_metric"]


def test_prepare_single_input_supervised_positional_adds_target_column() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    run = automl.prepare([1, 2, 3], [0, 1, 0], objectives=["accuracy"])

    assert set(run.data.schema.fields) == {"input", "target"}
    assert run.data.schema.fields["input"].semantic_type is Vector
    assert issubclass(run.data.schema.fields["target"].semantic_type, Target)
    assert set(run.data.column_names) == {"input", "target"}
    assert list(run.data.column("target")) == [0, 1, 0]
    assert [spec.name for spec in run.objectives] == ["accuracy"]


def test_prepare_unsupervised_rejects_metric_requiring_target() -> None:
    from hypergoal.api import AutoML
    from hypergoal.metrics.exceptions import MetricTypeMismatchError

    automl = AutoML(input_types=[Vector], output_type=Vector)
    with pytest.raises(MetricTypeMismatchError, match="cannot be satisfied"):
        automl.prepare([1, 2, 3], objectives=["accuracy"])


def test_prepare_multi_input_supervised_positional_parses_last_arg_as_y() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector, MatrixContinuousDense], output_type=Vector)
    run = automl.prepare(
        [1, 2], [[3], [4]], [0, 1], objectives=[hg_test_supervised_metric]
    )

    assert set(run.data.schema.fields) == {"input_0", "input_1", "target"}
    assert run.data.schema.fields["input_0"].semantic_type is Vector
    assert run.data.schema.fields["input_1"].semantic_type is MatrixContinuousDense
    assert issubclass(run.data.schema.fields["target"].semantic_type, Target)
    assert list(run.data.column("input_0")) == [1, 2]
    assert list(run.data.column("input_1")) == [[3], [4]]
    assert list(run.data.column("target")) == [0, 1]


def test_prepare_multi_input_keyword_form() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector, MatrixContinuousDense], output_type=Vector)
    run = automl.prepare(
        X=([1, 2], [[3], [4]]),
        y=[0, 1],
        objectives=[hg_test_supervised_metric],
        observables=[hg_test_observable_metric],
    )

    assert set(run.data.schema.fields) == {"input_0", "input_1", "target"}
    assert [spec.name for spec in run.observables] == ["hg_test_observable_metric"]


def test_automl_rejects_duplicate_input_types() -> None:
    from hypergoal.api import AutoML

    with pytest.raises(ValueError, match="Duplicate semantic types"):
        AutoML(input_types=[Vector, Vector], output_type=Vector)


def test_prepare_rejects_conflicting_positional_and_X() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    with pytest.raises(ValueError, match="positional inputs.*X="):
        automl.prepare([1, 2], X=[1, 2], objectives=OBJECTIVES)


def test_prepare_rejects_conflicting_positional_y_and_keyword_y() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    with pytest.raises(ValueError, match="positional y.*keyword y"):
        automl.prepare([1, 2], [0, 1], y=[0, 1], objectives=[hg_test_supervised_metric])


def test_prepare_validates_length_mismatch() -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    with pytest.raises(ValueError, match="Input length mismatch"):
        automl.prepare([1, 2, 3], [0, 1], objectives=[hg_test_supervised_metric])


def test_prepare_supports_hf_dataset_mode_and_dataset_path(tmp_path) -> None:
    from datasets import Dataset

    from hypergoal.api import AutoML

    ds = Dataset.from_dict({"input": [1, 2], "target": [0, 1]})
    automl = AutoML(input_types=[Vector], output_type=Vector)

    run = automl.prepare(ds, objectives=["accuracy"])
    assert list(run.data.column("input")) == [1, 2]
    assert list(run.data.column("target")) == [0, 1]

    path = tmp_path / "ds"
    ds.save_to_disk(str(path))
    run2 = automl.prepare(str(path), objectives=["accuracy"])
    assert list(run2.data.column("input")) == [1, 2]


def test_prepare_dataset_mode_rejects_extra_columns() -> None:
    from datasets import Dataset

    from hypergoal.api import AutoML

    ds = Dataset.from_dict({"input": [1], "target": [0], "extra": [5]})
    automl = AutoML(input_types=[Vector], output_type=Vector)
    with pytest.raises(ValueError, match="Extra"):
        automl.prepare(ds, objectives=["accuracy"])


def test_prepare_optional_numpy_arrays() -> None:
    np = pytest.importorskip("numpy")
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    run = automl.prepare(np.asarray([1, 2, 3]), objectives=OBJECTIVES)
    assert list(run.data.column("input")) == [1, 2, 3]


def test_fit_convenience_calls_prepare_then_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.api import AutoML, RunConfig, RunLoggingConfig, RunSearchConfig

    automl = AutoML(input_types=[Vector], output_type=Vector)
    sentinel = object()
    captured: dict[str, object] = {}

    def _fake_search(self, prepared, *, run=None):  # noqa: ANN001
        captured["prepared"] = prepared
        captured["run"] = run
        return sentinel

    monkeypatch.setattr(AutoML, "search", _fake_search)
    result = automl.fit(
        [1, 2, 3],
        objectives=OBJECTIVES,
        run=RunConfig(
            search=RunSearchConfig(
                max_generations=3,
                max_evaluations=9,
                search_timeout_s=12.5,
            ),
            logging=RunLoggingConfig(search_log_mode="jsonl"),
            observability={
                "telemetry": {"mode": "basic"},
                "model_updates": {"capture_level": "full"},
            },
        ),
    )

    assert result is sentinel
    prepared = captured["prepared"]
    assert list(prepared.data.column("input")) == [1, 2, 3]
    run = captured["run"]
    assert isinstance(run, RunConfig)
    assert run.search.max_generations == 3
    assert run.search.max_evaluations == 9
    assert run.search.search_timeout_s == 12.5
    assert run.logging.search_log_mode == "jsonl"
    assert run.observability == {
        "telemetry": {"mode": "basic"},
        "model_updates": {"capture_level": "full"},
    }


def test_fit_convenience_forwards_search_tty_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.api import AutoML, RunConfig, RunLoggingConfig

    automl = AutoML(input_types=[Vector], output_type=Vector)
    sentinel = object()
    captured: dict[str, object] = {}

    def _fake_search(self, prepared, *, run=None):  # noqa: ANN001
        captured["prepared"] = prepared
        captured["run"] = run
        return sentinel

    monkeypatch.setattr(AutoML, "search", _fake_search)
    result = automl.fit(
        [1, 2, 3],
        objectives=OBJECTIVES,
        run=RunConfig(logging=RunLoggingConfig(search_tty_policy="force")),
    )

    assert result is sentinel
    run = captured["run"]
    assert isinstance(run, RunConfig)
    assert run.logging.search_tty_policy == "force"


def test_fit_convenience_forwards_custom_observers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hypergoal.api import AutoML, RunConfig

    automl = AutoML(input_types=[Vector], output_type=Vector)
    sentinel = object()
    captured: dict[str, object] = {}

    def _fake_search(self, prepared, *, run=None):  # noqa: ANN001
        captured["prepared"] = prepared
        captured["run"] = run
        return sentinel

    monkeypatch.setattr(AutoML, "search", _fake_search)
    observer = ModelProbabilitiesArtifactObserver(output_dir=tmp_path / "artifacts")
    result = automl.fit(
        [1, 2, 3],
        objectives=OBJECTIVES,
        run=RunConfig(observers=[observer]),
    )

    assert result is sentinel
    run = captured["run"]
    assert isinstance(run, RunConfig)
    assert run.observers == [observer]


def test_fit_convenience_keeps_observers_none_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.api import AutoML

    automl = AutoML(input_types=[Vector], output_type=Vector)
    sentinel = object()
    captured: dict[str, object] = {}

    def _fake_search(self, prepared, *, run=None):  # noqa: ANN001
        captured["prepared"] = prepared
        captured["run"] = run
        return sentinel

    monkeypatch.setattr(AutoML, "search", _fake_search)
    result = automl.fit([1, 2, 3], objectives=OBJECTIVES)

    assert result is sentinel
    assert captured["run"] is None


def test_searchspace_resolve_filters_by_tags_regex_and_order() -> None:
    from hypergoal.api import SearchSpace
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import AlgorithmEntry

    class SklearnVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class NltkVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class TransformersVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    registry = {
        "SklearnVectorAlgorithm": AlgorithmEntry(
            cls=SklearnVectorAlgorithm,
            name="SklearnVectorAlgorithm",
            tags=frozenset({"sklearn"}),
        ),
        "NltkVectorAlgorithm": AlgorithmEntry(
            cls=NltkVectorAlgorithm,
            name="NltkVectorAlgorithm",
            tags=frozenset({"nltk"}),
        ),
        "TransformersVectorAlgorithm": AlgorithmEntry(
            cls=TransformersVectorAlgorithm,
            name="TransformersVectorAlgorithm",
            tags=frozenset({"transformers"}),
        ),
    }

    space = SearchSpace(
        include_tags=["sklearn", "nltk"],
        exclude_regex=["^Nltk"],
    )
    resolved, metadata = space.resolve(registry=registry)

    assert resolved == [SklearnVectorAlgorithm]
    assert metadata["resolved_algorithm_names"] == ["SklearnVectorAlgorithm"]
    assert metadata["resolution_source"] == "auto_registry"

    explicit = SearchSpace(
        algorithms=[NltkVectorAlgorithm, SklearnVectorAlgorithm],
        include_tags=["sklearn", "nltk"],
    )
    explicit_resolved, explicit_metadata = explicit.resolve(registry=registry)
    assert explicit_resolved == [NltkVectorAlgorithm, SklearnVectorAlgorithm]
    assert explicit_metadata["resolution_source"] == "explicit"


def test_search_rejects_empty_resolved_search_space(tmp_path: Path) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(ValueError, match="resolved to zero algorithms"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "empty-space"),
                search=RunSearchConfig(
                    search_space=SearchSpace(
                        include_tags=["__definitely_missing_tag__"]
                    ),
                    max_generations=1,
                ),
            ),
        )


def test_search_persists_search_space_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.optimization.search import PGESearch

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    def _fake_run(self, initial_state, evaluator, **kwargs):  # noqa: ANN001
        _ = initial_state, evaluator, kwargs
        return []

    monkeypatch.setattr(PGESearch, "run", _fake_run)

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(
                run_root=tmp_path / "metadata-run",
                run_id="metadata-run",
            ),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=1,
            ),
        ),
    )

    assert run.search_space_metadata["resolution_source"] == "explicit"
    assert run.search_space_metadata["resolved_algorithm_names"] == [
        "IdentityVectorAlgorithm"
    ]
    assert run.search_space_metadata_path.exists()
    loaded = run.load_search_space_metadata()
    assert loaded["run_id"] == "metadata-run"
    assert loaded["resolved_algorithm_names"] == ["IdentityVectorAlgorithm"]


def test_search_persists_run_config_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    def _fake_run_search_algorithm(**kwargs):  # noqa: ANN003
        _ = kwargs
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _fake_run_search_algorithm,
    )
    monkeypatch.setenv("HYPERGOAL_LLM_API_KEY_ENVS", "API_KEY")
    monkeypatch.setenv("API_KEY", "super-secret-token")

    automl = AutoML(
        input_types=[Vector],
        output_type=Vector,
        default_max_generations=7,
        default_population_size=9,
        default_selection_ratio=0.3,
        default_epsilon_greed=0.2,
        default_learning_factor=0.5,
        default_n_folds=3,
    )
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(
                run_root=tmp_path / "config-metadata",
                run_id="config-metadata",
            ),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm])
            ),
        ),
    )

    assert run.run_config_metadata_path.exists()
    assert run.run_config_metadata["max_generations"] == 7
    assert run.run_config_metadata["search"]["kind"] == "pge"
    assert run.run_config_metadata["search"]["population_size"] == 9
    assert run.run_config_metadata["evaluation"]["mode"] == "cv"
    assert run.run_config_metadata["evaluation"]["n_folds"] == 3
    assert run.run_config_metadata["evaluation"]["stratify"] == "auto"
    assert run.run_config_metadata["telemetry"]["mode"] == "basic"
    assert run.run_config_metadata["telemetry"]["sinks"] == ["local"]
    assert run.run_config_metadata["telemetry"]["snapshot_period_s"] == 1.0
    assert run.run_config_metadata["telemetry"]["emit_periodic_snapshots"] is True
    assert run.run_config_metadata["telemetry"]["hypervolume_reference"] is None
    external_config = run.run_config_metadata["external_config"]
    assert external_config["schema_version"] == "v1"
    assert external_config["values"]["llm.api_key_envs"] == ["API_KEY"]
    assert external_config["origins"]["llm.api_key_envs"] == "env"
    assert "super-secret-token" not in json.dumps(run.run_config_metadata)
    loaded = run.load_run_config_metadata()
    assert loaded["run_id"] == "config-metadata"
    assert loaded["search"]["population_size"] == 9
    assert loaded["telemetry"]["mode"] == "basic"


def test_search_run_id_only_replaces_existing_run_root_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    run_root = tmp_path / ".hypergoal" / "runs" / "replace-me"
    (run_root / "meta").mkdir(parents=True, exist_ok=True)
    stale = run_root / "meta" / "stale.txt"
    stale.write_text("old", encoding="utf-8")

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        lambda **kwargs: [],
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_id="replace-me"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=1,
            ),
        ),
    )

    assert run.run_root == run_root.resolve(strict=False)
    assert stale.exists() is False


def test_search_rejects_existing_run_root_when_delete_existing_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    monkeypatch.setenv("HYPERGOAL_HOME", str(tmp_path / ".hypergoal"))
    run_root = tmp_path / ".hypergoal" / "runs" / "do-not-replace"
    run_root.mkdir(parents=True, exist_ok=True)

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(FileExistsError, match="delete_existing is disabled"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_id="do-not-replace", delete_existing=False),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_generations=1,
                ),
            ),
        )


def test_search_rejects_dangerous_delete_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    monkeypatch.chdir(tmp_path)
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(ValueError, match="dangerous run_root target"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path, delete_existing=True),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_generations=1,
                ),
            ),
        )


@pytest.mark.parametrize("invalid_run_id", ["", "   ", "nested/run", r"nested\\run"])
def test_search_rejects_invalid_run_id_values(
    invalid_run_id: str, tmp_path: Path
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    with pytest.raises(ValueError, match="run_id"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_id=invalid_run_id),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_generations=1,
                ),
            ),
        )


def test_search_marks_fireworks_profile_as_api_key_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunHyperpriorsConfig,
        RunIOConfig,
        RunLLMConfig,
    )
    import hypergoal.optimization.hyperpriors.llm.providers.openai_compatible as llm_provider

    captured: dict[str, object] = {}

    class _FailAfterGatewayInit:
        def __init__(self, *, runtime_config, capability):  # noqa: ANN001
            captured["provider_profile"] = runtime_config.provider_profile
            captured["requires_api_key"] = capability.requires_api_key
            raise RuntimeError("stop-after-gateway-init")

    monkeypatch.setattr(llm_provider, "OpenAICompatibleAdapter", _FailAfterGatewayInit)
    monkeypatch.setenv("API_KEY", "super-secret-token")

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_config = RunConfig(
        io=RunIOConfig(run_root=tmp_path / "runs" / "llm-fireworks", run_id="llm-fw"),
        hyperpriors=RunHyperpriorsConfig(enabled=True, backend="llm"),
        llm=RunLLMConfig(
            endpoint_url="https://api.fireworks.ai/inference/v1",
            model="accounts/fireworks/models/gpt-oss-120b",
            provider_profile="fireworks",
            api_key_envs=("API_KEY",),
            require_structured_outputs=True,
            require_json_schema=True,
        ),
    )

    with pytest.raises(RuntimeError, match="stop-after-gateway-init"):
        automl.search(prepared, run=run_config)

    assert captured["provider_profile"] == "fireworks"
    assert captured["requires_api_key"] is True


def test_search_run_loads_model_update_artifacts(tmp_path: Path) -> None:
    from hypergoal.api.automl import SearchRun

    run_root = tmp_path / "run"
    evidence_root = run_root / "evidence"
    artifacts_root = run_root / "artifacts"
    evidence_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    update = ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-model",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        method="boolean",
        target="TGT",
        value=True,
        n_options=None,
        mode="compact",
        before={"p_true": 0.5},
        after={"p_true": 0.7},
        delta={"p_true": 0.2, "signed_delta": 0.2, "abs_delta": 0.2},
    )
    summary = ModelDriftSummary(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-model",
        generation=0,
        updates_total=1,
        updates_by_method={"boolean": 1},
        abs_delta_by_method={"boolean": 0.2},
        top_target_deltas=[
            {
                "target": "TGT",
                "abs_delta": 0.2,
                "signed_delta": 0.2,
                "updates": 1,
            }
        ],
        source_counts={"base": 1},
        parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
    )

    (artifacts_root / "model_updates.jsonl").write_text(
        json.dumps(update.to_dict()) + "\n",
        encoding="utf-8",
    )
    (artifacts_root / "model_drift_summary.jsonl").write_text(
        json.dumps(summary.to_dict()) + "\n",
        encoding="utf-8",
    )
    graph_filenames = build_model_graph_filenames(generation=0, graph_mode="overlay")
    (artifacts_root / graph_filenames["json"]).write_text(
        json.dumps(
            {
                "schema_version": MODEL_GRAPH_SCHEMA_VERSION,
                "run_id": "run-model",
                "generation": 0,
                "graph_mode": "overlay",
                "metric": "empirical",
                "oriented": "LR",
                "nodes": [],
                "edges": [],
                "summary": {"nodes_total": 0},
            }
        ),
        encoding="utf-8",
    )
    search_space_metadata_path = run_root / "search_space_metadata.json"
    search_space_metadata_path.write_text("{}", encoding="utf-8")
    run_config_metadata_path = run_root / "run_config_metadata.json"
    run_config_metadata_path.write_text("{}", encoding="utf-8")

    run = SearchRun(
        run_id="run-model",
        run_root=run_root,
        evidence_root=evidence_root,
        artifacts_root=artifacts_root,
        results=[],
        search_space_metadata={},
        search_space_metadata_path=search_space_metadata_path,
        run_config_metadata={},
        run_config_metadata_path=run_config_metadata_path,
        success=True,
        termination_reason="max_generations_reached",
        error_message=None,
        search_summary_path=run_root / "search_summary.json",
    )

    updates = run.load_model_updates()
    summaries = run.load_model_drift_summaries()
    graph = run.load_model_graph(0)

    assert len(updates) == 1
    assert updates[0].evaluation_id == "eval-1"
    assert len(summaries) == 1
    assert summaries[0].parameter_counts["boolean"] == 1
    assert graph.metric == "empirical"


def test_search_holdout_mode_wires_evaluation_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    def _fake_run_search_algorithm(**kwargs):  # noqa: ANN003
        _ = kwargs
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _fake_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "holdout", run_id="holdout"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=2,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode="holdout",
                test_size=0.3,
                stratify=False,
                evaluation_timeout_s=12.5,
                evaluation_memory_limit_bytes=1024,
            ),
        ),
    )

    assert run.run_config_metadata["max_generations"] == 2
    assert run.run_config_metadata["evaluation"]["mode"] == "holdout"
    assert run.run_config_metadata["evaluation"]["test_size"] == 0.3
    assert run.run_config_metadata["evaluation"]["stratify"] is False
    assert run.run_config_metadata["evaluation"]["timeout_s"] == 12.5
    assert run.run_config_metadata["evaluation"]["memory_limit_bytes"] == 1024


def test_search_rejects_custom_evaluator_conflicting_eval_args(tmp_path: Path) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.runtime.evaluation import Evaluator

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class DummyEvaluator(Evaluator):
        def evaluate(
            self,
            pipeline,
            data,
            *,
            objectives,
            observables=None,
            evaluation_seq=None,
        ):  # noqa: ANN001
            _ = pipeline, data, objectives, observables, evaluation_seq
            raise NotImplementedError

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(ValueError, match="evaluator is provided"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "conflict-evaluator"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                ),
                evaluation=RunEvaluationConfig(
                    evaluator=DummyEvaluator(),
                    n_folds=3,
                    stratify=False,
                ),
            ),
        )


def test_search_rejects_custom_search_algorithm_conflicting_pge_args(
    tmp_path: Path,
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class DummySearch:
        def run(
            self, initial_state, evaluator, *, max_generations: int
        ):  # noqa: ANN001
            _ = initial_state, evaluator, max_generations
            return []

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(ValueError, match="search_algorithm is provided"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "conflict-search"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    search_algorithm=DummySearch(),
                    population_size=5,
                ),
            ),
        )


def test_search_accepts_custom_evaluator_and_custom_search_algorithm(
    tmp_path: Path,
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunLoggingConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.runtime.evaluation import Evaluator

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class DummyEvaluator(Evaluator):
        def evaluate(
            self,
            pipeline,
            data,
            *,
            objectives,
            observables=None,
            evaluation_seq=None,
        ):  # noqa: ANN001
            _ = pipeline, data, objectives, observables, evaluation_seq
            raise NotImplementedError

    class DummySearch:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def run(
            self, initial_state, evaluator, *, max_generations: int
        ):  # noqa: ANN001
            _ = initial_state, evaluator
            self.calls.append(max_generations)
            return []

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    search = DummySearch()

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "custom-run", run_id="custom-run"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                search_algorithm=search,
                max_generations=2,
            ),
            evaluation=RunEvaluationConfig(evaluator=DummyEvaluator()),
            logging=RunLoggingConfig(search_log_mode="plain"),
        ),
    )

    assert search.calls == [2]
    assert run.run_config_metadata["search"]["kind"] == "custom"
    assert run.run_config_metadata["evaluation"]["mode"] == "custom"


def test_search_rejects_custom_search_algorithm_rich_mode_without_observer_hooks(
    tmp_path: Path,
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunLoggingConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class DummySearch:
        def run(
            self, initial_state, evaluator, *, max_generations: int
        ):  # noqa: ANN001
            _ = initial_state, evaluator, max_generations
            return []

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(
        ValueError,
        match="requires a custom search_algorithm that exposes observer hooks",
    ):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "custom-rich-without-hooks"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    search_algorithm=DummySearch(),
                    max_generations=1,
                ),
                logging=RunLoggingConfig(search_log_mode="jsonl"),
            ),
        )


def test_search_custom_pge_rich_mode_injects_session_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunLoggingConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.optimization.search import PGESearch

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    custom_search = PGESearch(population_size=3)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "custom-rich-with-hooks"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                search_algorithm=custom_search,
                max_generations=1,
            ),
            logging=RunLoggingConfig(search_log_mode="jsonl"),
        ),
    )

    algo = captured["search_algorithm"]
    assert algo is custom_search
    composite = custom_search.observer
    observers = getattr(composite, "observers", ())
    assert any(type(obs).__name__ == "_SessionObserver" for obs in observers)
    assert run.run_config_metadata["search"]["kind"] == "custom"
    assert run.run_config_metadata["search"]["observers_count"] == len(observers)


def test_search_error_path_writes_terminal_run_end(tmp_path: Path) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunLoggingConfig,
        RunSearchConfig,
        SearchSpace,
        SearchRunFailedError,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    class ExplodingSearch:
        def run(
            self, initial_state, evaluator, *, max_generations: int
        ):  # noqa: ANN001
            _ = initial_state, evaluator, max_generations
            raise RuntimeError("boom")

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "terminal-error"

    with pytest.raises(SearchRunFailedError) as excinfo:
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=run_root, run_id="terminal-error"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    search_algorithm=ExplodingSearch(),
                    max_generations=1,
                ),
                logging=RunLoggingConfig(search_log_mode="plain"),
            ),
        )
    assert excinfo.value.cause_type == "RuntimeError"
    assert excinfo.value.cause_message == "boom"
    assert isinstance(excinfo.value.__cause__, RuntimeError)

    events = [
        json.loads(line)
        for line in (run_root / "artifacts" / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    terminal = [event for event in events if event["event_type"] == "run_end"]
    assert len(terminal) == 1
    assert terminal[0]["payload"]["termination_reason"] == "error"
    assert "RuntimeError: boom" in terminal[0]["payload"]["error_message"]


def test_search_rejects_eval_mode_specific_conflicts(tmp_path: Path) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    with pytest.raises(ValueError, match="test_size is only supported"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "cv-conflict"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_generations=1,
                ),
                evaluation=RunEvaluationConfig(evaluation_mode="cv", test_size=0.2),
            ),
        )
    with pytest.raises(ValueError, match="n_folds is only supported"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "holdout-conflict"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_generations=1,
                ),
                evaluation=RunEvaluationConfig(evaluation_mode="holdout", n_folds=3),
            ),
        )


def test_search_wires_cv_params_to_pge_and_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module
    from hypergoal.optimization.search import PGESearch
    from hypergoal.runtime.evaluation import CrossValidationEvaluator, InlineExecutor
    from hypergoal.runtime.seeding import derive_seed

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    executor = InlineExecutor()
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    _ = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "wiring-cv"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=4,
                population_size=11,
                selection_ratio=0.4,
                epsilon_greed=0.3,
                learning_factor=0.7,
                random_state=123,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode="cv",
                n_folds=4,
                stratify=True,
                executor=executor,
                evaluation_timeout_s=9.5,
                evaluation_memory_limit_bytes=2048,
            ),
        ),
    )

    assert captured["max_generations"] == 4
    search_algorithm = captured["search_algorithm"]
    assert isinstance(search_algorithm, PGESearch)
    assert search_algorithm.population_size == 11
    assert search_algorithm.k == 4
    assert search_algorithm.epsilon_greed == 0.3
    assert search_algorithm.learning_factor == 0.7
    assert (
        search_algorithm._rng.getstate()
        == Random(derive_seed(123, "search")).getstate()
    )

    evaluator = captured["evaluator"]
    assert isinstance(evaluator, CrossValidationEvaluator)
    assert evaluator._executor is executor
    assert evaluator._timeout_s == 9.5
    assert evaluator._memory_limit_bytes == 2048
    assert evaluator._config.n_folds == 4
    assert evaluator._config.stratify is True
    assert evaluator._config.random_state == 123


def test_search_wires_holdout_defaults_to_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module
    from hypergoal.optimization.search import PGESearch
    from hypergoal.runtime.evaluation import HoldoutEvaluator, InlineExecutor

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    executor = InlineExecutor()
    automl = AutoML(
        input_types=[Vector],
        output_type=Vector,
        default_population_size=13,
        default_selection_ratio=0.5,
        default_epsilon_greed=0.25,
        default_learning_factor=0.9,
        default_evaluation_mode="holdout",
        default_test_size=0.33,
        default_evaluation_stratify=False,
        default_executor=executor,
        default_evaluation_timeout_s=15.0,
        default_evaluation_memory_limit_bytes=4096,
    )
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    _ = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "wiring-holdout"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            ),
            evaluation=RunEvaluationConfig(evaluation_timeout_s=20.0),
        ),
    )

    assert captured["max_generations"] == 10
    search_algorithm = captured["search_algorithm"]
    assert isinstance(search_algorithm, PGESearch)
    assert search_algorithm.population_size == 13
    assert search_algorithm.k == 6
    assert search_algorithm.epsilon_greed == 0.25
    assert search_algorithm.learning_factor == 0.9

    evaluator = captured["evaluator"]
    assert isinstance(evaluator, HoldoutEvaluator)
    assert evaluator._executor is executor
    assert evaluator._timeout_s == 20.0
    assert evaluator._memory_limit_bytes == 4096
    assert evaluator._config.test_size == 0.33
    assert evaluator._config.stratify is False


def test_search_resolves_model_updates_env_to_default_pge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module
    from hypergoal.optimization.search import PGESearch

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "full")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS", "7")
    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "model-updates-env"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=1,
            ),
        ),
    )

    search_algorithm = captured["search_algorithm"]
    assert isinstance(search_algorithm, PGESearch)
    assert search_algorithm.model_update_capture_level == "full"
    assert search_algorithm.model_update_top_contexts == 7
    assert run.run_config_metadata["search"]["model_update_capture_level"] == "full"
    assert run.run_config_metadata["search"]["model_update_top_contexts"] == 7


def test_search_observability_argument_overrides_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module
    from hypergoal.optimization.search import PGESearch

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setenv("HYPERGOAL_TELEMETRY_MODE", "full")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_CAPTURE_LEVEL", "full")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_SUMMARY_LEVEL", "detailed")
    monkeypatch.setenv("HYPERGOAL_MODEL_UPDATE_TOP_CONTEXTS", "11")
    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "observability-arg"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=1,
            ),
            observability={
                "telemetry": {"mode": "off"},
                "model_updates": {
                    "capture_level": "compact",
                    "summary_level": "off",
                    "top_contexts": 5,
                    "export_to_telemetry": False,
                },
            },
        ),
    )

    search_algorithm = captured["search_algorithm"]
    assert isinstance(search_algorithm, PGESearch)
    assert search_algorithm.model_update_capture_level == "compact"
    assert search_algorithm.model_update_summary_level == "off"
    assert search_algorithm.model_update_top_contexts == 5
    assert run.run_config_metadata["observability"]["telemetry"]["mode"] == "off"
    assert run.run_config_metadata["observability"]["model_updates"] == {
        "capture_level": "compact",
        "summary_level": "off",
        "top_contexts": 5,
        "export_to_telemetry": False,
    }


def test_search_registry_resolution_autoloads_known_contrib_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import AutoML, RunConfig, RunIOConfig, RunSearchConfig
    import hypergoal.api._contrib_autoload as autoload_module
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    attempted: list[str] = []

    import importlib

    real_import_module = importlib.import_module

    def _fake_import_module(name: str):  # noqa: ANN202
        if name in {"hypergoal_missing_a", "hypergoal_missing_b"}:
            attempted.append(name)
            raise ModuleNotFoundError(name)
        return real_import_module(name)

    monkeypatch.setattr(
        autoload_module,
        "AUTOLOAD_CONTRIB_MODULES",
        ("hypergoal_missing_a", "hypergoal_missing_b"),
    )
    autoload_module.AUTOLOAD_SKIPPED_ONCE.clear()
    monkeypatch.setattr(autoload_module.importlib, "import_module", _fake_import_module)
    monkeypatch.setattr(
        automl_module.runtime_bootstrap,
        "resolve_search_space_or_raise",
        lambda search_space: (  # noqa: ARG005
            autoload_module.autoload_known_contrib_modules(),
            [IdentityVectorAlgorithm],
            {"resolution_source": "auto_registry"},
            {"schema_version": "search_registry_manifest.v1", "entries": []},
        )[1:],
    )
    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        lambda **kwargs: [],  # noqa: ARG005
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "autoload-registry"),
            search=RunSearchConfig(max_generations=1),
        ),
    )

    assert attempted == ["hypergoal_missing_a", "hypergoal_missing_b"]


def test_search_explicit_algorithms_skips_contrib_autoload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api._contrib_autoload as autoload_module
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    attempted: list[str] = []

    def _fake_import_module(name: str) -> None:
        attempted.append(name)
        raise RuntimeError("autoload should not run for explicit algorithms")

    monkeypatch.setattr(
        autoload_module,
        "AUTOLOAD_CONTRIB_MODULES",
        ("hypergoal_should_not_import",),
    )
    autoload_module.AUTOLOAD_SKIPPED_ONCE.clear()
    monkeypatch.setattr(autoload_module.importlib, "import_module", _fake_import_module)
    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        lambda **kwargs: [],  # noqa: ARG005
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "autoload-explicit"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=1,
            ),
        ),
    )

    assert attempted == []


def test_search_autoload_warns_once_on_non_missing_import_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import AutoML, RunConfig, RunIOConfig, RunSearchConfig
    import hypergoal.api._contrib_autoload as autoload_module
    from hypergoal.core.algorithms import AlgorithmBase
    import hypergoal.api.automl as automl_module

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    import importlib

    real_import_module = importlib.import_module

    def _fake_import_module(name: str):  # noqa: ANN202
        if name == "hypergoal_broken":
            raise RuntimeError("boom")
        return real_import_module(name)

    monkeypatch.setattr(
        autoload_module,
        "AUTOLOAD_CONTRIB_MODULES",
        ("hypergoal_broken",),
    )
    autoload_module.AUTOLOAD_SKIPPED_ONCE.clear()
    monkeypatch.setattr(autoload_module.importlib, "import_module", _fake_import_module)
    monkeypatch.setattr(
        automl_module.runtime_bootstrap,
        "resolve_search_space_or_raise",
        lambda search_space: (  # noqa: ARG005
            autoload_module.autoload_known_contrib_modules(),
            [IdentityVectorAlgorithm],
            {"resolution_source": "auto_registry"},
            {"schema_version": "search_registry_manifest.v1", "entries": []},
        )[1:],
    )
    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        lambda **kwargs: [],  # noqa: ARG005
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.warns(
        RuntimeWarning,
        match="Contrib autoload skipped hypergoal_broken: RuntimeError: boom",
    ):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "autoload-warn-first"),
                search=RunSearchConfig(max_generations=1),
            ),
        )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "autoload-warn-second"),
                search=RunSearchConfig(max_generations=1),
            ),
        )
    runtime_warnings = [
        item for item in recorded if issubclass(item.category, RuntimeWarning)
    ]
    assert runtime_warnings == []


def test_search_defaults_evaluation_log_artifacts_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.runtime.evaluation import CrossValidationEvaluator

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "log-artifacts-default-off"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            ),
        ),
    )

    evaluator = captured["evaluator"]
    assert isinstance(evaluator, CrossValidationEvaluator)
    assert evaluator._config.log_artifacts is False
    assert run.run_config_metadata["evaluation"]["log_artifacts"] is False


def test_search_evaluation_log_artifacts_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.runtime.evaluation import CrossValidationEvaluator

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )
    monkeypatch.setenv("HYPERGOAL_EVAL_LOG_ARTIFACTS", "1")

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "log-artifacts-env-on"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            ),
        ),
    )

    evaluator = captured["evaluator"]
    assert isinstance(evaluator, CrossValidationEvaluator)
    assert evaluator._config.log_artifacts is True
    assert run.run_config_metadata["evaluation"]["log_artifacts"] is True


def test_search_evaluation_log_artifacts_argument_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunEvaluationConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.runtime.evaluation import CrossValidationEvaluator

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )
    monkeypatch.setenv("HYPERGOAL_EVAL_LOG_ARTIFACTS", "0")

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "log-artifacts-arg-on"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            ),
            evaluation=RunEvaluationConfig(evaluation_log_artifacts=True),
        ),
    )

    evaluator = captured["evaluator"]
    assert isinstance(evaluator, CrossValidationEvaluator)
    assert evaluator._config.log_artifacts is True
    assert run.run_config_metadata["evaluation"]["log_artifacts"] is True


def test_search_default_pge_injects_search_session_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.optimization.search import PGESearch

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "logging-observer-default"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            ),
        ),
    )

    algo = captured["search_algorithm"]
    assert isinstance(algo, PGESearch)
    composite = algo.observer
    observers = getattr(composite, "observers", ())
    assert any(type(obs).__name__ == "_SessionObserver" for obs in observers)
    assert run.run_config_metadata["logging"]["search_log_mode"] == "interactive"


def test_search_wires_run_stop_conditions_to_runner_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    import hypergoal.api.automl as automl_module
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    captured: dict[str, object] = {}

    def _capture_run_search_algorithm(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        automl_module.runtime_search_runner,
        "run_search_algorithm",
        _capture_run_search_algorithm,
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=tmp_path / "wiring-run-stop-conditions"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                max_generations=4,
                max_evaluations=7,
                search_timeout_s=3.5,
            ),
        ),
    )

    assert captured["max_generations"] == 4
    assert captured["max_evaluations"] == 7
    assert captured["search_timeout_s"] == 3.5
    assert run.run_config_metadata["max_generations"] == 4
    assert run.run_config_metadata["max_evaluations"] == 7
    assert run.run_config_metadata["search_timeout_s"] == 3.5


def test_search_rejects_invalid_run_stop_condition_values(tmp_path: Path) -> None:
    from hypergoal.api import (
        AutoML,
        RunConfig,
        RunIOConfig,
        RunSearchConfig,
        SearchSpace,
    )
    from hypergoal.core.algorithms import AlgorithmBase

    class IdentityVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    with pytest.raises(ValueError, match="max_evaluations must be >= 1"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "invalid-max-evals"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    max_evaluations=0,
                ),
            ),
        )

    with pytest.raises(ValueError, match="search_timeout_s must be > 0"):
        automl.search(
            prepared,
            run=RunConfig(
                io=RunIOConfig(run_root=tmp_path / "invalid-timeout"),
                search=RunSearchConfig(
                    search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
                    search_timeout_s=0.0,
                ),
            ),
        )
