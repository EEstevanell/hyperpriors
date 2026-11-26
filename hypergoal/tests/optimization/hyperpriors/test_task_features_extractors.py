from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.data.schema import DataSchema, FieldSpec
from hypergoal.core.grammar import CategoricalValue, build_prefix_graph
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.task_features import (
    CoreTaskFeatureExtractor,
    TaskFeatureExtractionService,
    TaskFeatureInput,
)
from hypergoal.optimization.search.state import SearchState
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.types import (
    MatrixContinuousDense,
    Target,
    VectorContinuous,
)


class Tunable(AlgorithmBase):
    def __init__(self, *, mode: CategoricalValue("bad", "good") = "bad") -> None:
        self.mode = str(mode)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class _RegressionRef(DataSourceRef):
    def __init__(self, *, rows: int | None = None) -> None:
        self.schema = DataSchema(
            fields={
                "x0": FieldSpec(name="x0", semantic_type=MatrixContinuousDense),
                "target": FieldSpec(
                    name="target", semantic_type=Target[VectorContinuous]
                ),
            }
        )
        if rows is not None:
            self.num_rows = rows

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


class _NoTargetRef(DataSourceRef):
    def __init__(self) -> None:
        self.schema = DataSchema(
            fields={
                "x0": FieldSpec(name="x0", semantic_type=MatrixContinuousDense),
            }
        )

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


class _InvalidSchemaRef(DataSourceRef):
    def __init__(self) -> None:
        self.schema = object()

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


def _make_state(*, data_ref: DataSourceRef) -> SearchState:
    graph = build_prefix_graph(
        algorithms=[Tunable],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)

    return SearchState(
        run_id="test-run",
        graph=graph,
        data_ref=data_ref,
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=False),
        hyperpriors_generator=None,
        artifacts_root=Path("."),
    )


def test_core_task_feature_extractor_is_deterministic() -> None:
    extractor = CoreTaskFeatureExtractor()
    input_payload = TaskFeatureInput(
        state=_make_state(data_ref=_RegressionRef(rows=1234)),
        dataset_description="  IMDb sentiment dataset.  ",
    )

    first = extractor.extract(input=input_payload)
    second = extractor.extract(input=input_payload)

    assert first == second
    assert first["problem_family"] == "regression"
    assert first["dataset_num_rows"] == "1234"
    assert first["dataset_description"] == "IMDb sentiment dataset."


def test_core_task_feature_extractor_emits_unknown_for_missing_fields() -> None:
    extractor = CoreTaskFeatureExtractor()
    task_features = extractor.extract(
        input=TaskFeatureInput(state=_make_state(data_ref=_NoTargetRef()))
    )

    assert task_features["problem_family"] == "unsupervised"
    assert task_features["output_type_name"] == "unknown"
    assert task_features["dataset_num_rows"] == "unknown"
    assert task_features["dataset_description"] == "unknown"


def test_task_feature_service_merges_in_fixed_order_and_sorts_keys() -> None:
    class _FirstExtractor:
        def name(self) -> str:
            return "first"

        def supports(self, *, input: TaskFeatureInput) -> bool:
            _ = input
            return True

        def extract(self, *, input: TaskFeatureInput) -> dict[str, str]:
            _ = input
            return {"problem_family": "classification", "z_key": "z"}

    class _SecondExtractor:
        def name(self) -> str:
            return "second"

        def supports(self, *, input: TaskFeatureInput) -> bool:
            _ = input
            return True

        def extract(self, *, input: TaskFeatureInput) -> dict[str, str]:
            _ = input
            return {"problem_family": "override", "a_key": "a"}

    service = TaskFeatureExtractionService(
        extractors=(_FirstExtractor(), _SecondExtractor())
    )
    merged = service.extract(
        input=TaskFeatureInput(state=_make_state(data_ref=_RegressionRef()))
    )

    assert merged["problem_family"] == "classification"
    assert list(merged.keys()) == ["a_key", "problem_family", "z_key"]


def test_task_feature_service_raises_typed_error_for_invalid_schema() -> None:
    service = TaskFeatureExtractionService.default()
    with pytest.raises(HyperpriorsConfigError):
        service.extract(
            input=TaskFeatureInput(state=_make_state(data_ref=_InvalidSchemaRef()))
        )


def test_task_feature_and_backend_modules_do_not_import_legacy_runtime_code() -> None:
    from hypergoal.optimization.hyperpriors import task_features
    from hypergoal.optimization.hyperpriors.task_features import service
    from hypergoal.optimization.hyperpriors.task_features.extractors import core
    from hypergoal.optimization.hyperpriors.strategies.single_chunk import backends

    modules = (task_features, service, core, backends)
    for module in modules:
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("legacy")
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("legacy")
