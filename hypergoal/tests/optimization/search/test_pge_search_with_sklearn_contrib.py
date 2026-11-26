from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
import uuid

import pytest

from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.grammar import PrefixGraph, build_prefix_graph
from hypergoal.core.grammar.prefix_graph import Node
from hypergoal.core.registry import filter_algorithms
from hypergoal.core.registry._testing import clear_registry
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.types import MatrixContinuousDense, Target, VectorCategorical


def _load_sklearn_algorithms() -> list[type]:
    pytest.importorskip("sklearn")

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name)

    import hypergoal_sklearn  # noqa: F401

    algs = filter_algorithms(tags={"sklearn"})
    assert algs
    return algs


def _has_start_to_end_path(graph: PrefixGraph) -> bool:
    seen: set[Node] = set()
    q: deque[Node] = deque([graph.start])
    while q:
        n = q.popleft()
        if n in seen:
            continue
        seen.add(n)
        if n == graph.end:
            return True
        q.extend(graph.successors(n))
    return False


def test_sklearn_prefix_graph_has_valid_classification_search_space() -> None:
    algs = _load_sklearn_algorithms()

    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[MatrixContinuousDense],
        output_type=VectorCategorical,
        include_target=True,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)


def test_sklearn_prefix_graph_sampling_runs_pipeline_on_toy_data() -> None:
    np = pytest.importorskip("numpy")
    algs = _load_sklearn_algorithms()

    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[MatrixContinuousDense],
        output_type=VectorCategorical,
        include_target=True,
    )

    X = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.5, 0.5, 0.2],
            [0.2, 0.7, 0.8],
            [1.2, 0.1, 0.3],
            [0.9, 0.9, 0.4],
        ]
    )
    y = np.asarray([0, 1, 0, 1, 1, 0])

    success = False
    for attempt in range(12):
        sampler = ModelSampler(
            ProbabilityModel(),
            random_state=7 + attempt,
        )
        pipeline, _trace = sample_pipeline_from_prefix_graph(
            graph,
            sampler,
            registry=algs,
            max_iterations=100,
        )
        try:
            values = pipeline.run(
                root_values={
                    MatrixContinuousDense: X,
                    Target[VectorCategorical]: y,
                }
            )
        except Exception:
            continue

        assert VectorCategorical in values
        assert len(values[VectorCategorical]) == len(y)
        success = True
        break

    assert success, "Could not sample an executable sklearn pipeline in 12 attempts."


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _DummyEvaluator(Evaluator):
    def evaluate(
        self,
        pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = data, objectives, observables, evaluation_seq
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(float(len(pipeline.steps)),),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def _artifacts_root(run_id: str) -> Path:
    return (
        Path("/tmp/hypergoal-tests/search/test_pge_search_with_sklearn_contrib")
        / run_id
    )


def test_pge_search_runs_over_sklearn_search_space() -> None:
    algs = _load_sklearn_algorithms()

    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[MatrixContinuousDense],
        output_type=VectorCategorical,
        include_target=True,
    )

    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    state = SearchState(
        run_id="sklearn-search-space",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("sklearn-search-space"),
    )

    final_state = PGESearch(
        population_size=4,
        selection_ratio=0.5,
        random_state=11,
    ).run_state(state, _DummyEvaluator(), max_generations=1)

    assert final_state.archive
