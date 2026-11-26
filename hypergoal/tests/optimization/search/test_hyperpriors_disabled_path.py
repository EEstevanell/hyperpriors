"""Disabled-path regression test for Hyperpriors.

When hyperpriors.enabled=false, search must:
- Create no artifacts/hyperpriors/ subtree.
- Keep all evidence source values as 'base_no_hyperpriors'.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.pipeline import Pipeline
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.types import MatrixContinuousDense, VectorContinuous


class _Algo(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        return [0.0]


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _PassEvaluator(Evaluator):
    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = data, objectives, observables, evaluation_seq
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(1.0,),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def test_disabled_hyperpriors_creates_no_artifact_subtree(tmp_path: Path) -> None:
    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)

    config = HyperpriorsConfig(enabled=False)
    state = SearchState(
        run_id="disabled-test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=config,
        hyperpriors_generator=None,
        artifacts_root=tmp_path / "artifacts",
    )

    search = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        random_state=42,
    )
    final_state = search.run_state(
        state,
        _PassEvaluator(),
        max_generations=2,
    )

    # No hyperpriors artifact subtree should exist.
    hyperpriors_dir = tmp_path / "artifacts" / "hyperpriors"
    assert (
        not hyperpriors_dir.exists()
    ), "artifacts/hyperpriors/ must not be created when Hyperpriors is disabled"

    # All evidence should have source="base_no_hyperpriors".
    for gen in final_state.generations:
        for ev in gen.evidence:
            assert ev.source == "base_no_hyperpriors", (
                f"Expected source='base_no_hyperpriors' but got source='{ev.source}' "
                f"for evaluation {ev.evaluation_id}"
            )
