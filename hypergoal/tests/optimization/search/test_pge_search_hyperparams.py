from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import CategoricalValue, build_prefix_graph
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.typesystem import SemanticType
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


class X(SemanticType):
    pass


class Y(SemanticType):
    pass


class Tunable(AlgorithmBase):
    def __init__(self, *, mode: CategoricalValue("bad", "good") = "bad") -> None:
        self.mode = str(mode)

    def run(self, x: X) -> Y:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _ModeEvaluator(Evaluator):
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
        step = pipeline.steps[0]
        assert isinstance(step, Tunable)
        score = 1.0 if step.mode == "good" else 0.0
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(score,),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def _artifacts_root(run_id: str) -> Path:
    return Path("/tmp/hypergoal-tests/search/test_pge_search_hyperparams") / run_id


def test_pge_search_learns_categorical_hyperparam_weights() -> None:
    graph = build_prefix_graph(
        algorithms=[Tunable],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    model = ProbabilityModel()
    state = SearchState(
        run_id="test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=model,
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("test"),
    )

    search = PGESearch(
        population_size=20,
        selection_ratio=0.2,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
    )
    final_state = search.run_state(state, _ModeEvaluator(), max_generations=1)

    weights = final_state.base_model.get_categorical("Tunable_mode", n_options=2)
    assert weights is not None
    assert weights[1] > weights[0]  # "good" option (index 1) reinforced


def test_pge_search_model_updates_include_trace_option_label_for_categorical() -> None:
    graph = build_prefix_graph(
        algorithms=[Tunable],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    state = SearchState(
        run_id="labels-test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("labels-test"),
    )

    @dataclass(slots=True)
    class _Observer:
        updates: list[object]

        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self, state: object, pipeline_repr: str, source: str
        ) -> None:
            _ = state, pipeline_repr, source

        def on_evaluation_end(self, evidence: object) -> None:
            _ = evidence

        def on_generation_end(self, generation: object) -> None:
            _ = generation

        def on_model_update_batch(
            self,
            state: object,
            generation: int,
            updates: list[object],
            summary: object,
        ) -> None:
            _ = state, generation, summary
            self.updates.extend(updates)

        def on_run_end(self, results: object) -> None:
            _ = results

    observer = _Observer(updates=[])
    search = PGESearch(
        population_size=10,
        selection_ratio=0.5,
        epsilon_greed=0.0,
        learning_factor=1.0,
        random_state=0,
        observers=[observer],
    )
    search.run_state(state, _ModeEvaluator(), max_generations=1)

    categorical = [
        update
        for update in observer.updates
        if getattr(update, "method", None) == "categorical"
        and getattr(update, "target", None) == "Tunable_mode"
    ]
    assert categorical
    assert any(
        getattr(update, "option_label", None) in {"bad", "good"}
        for update in categorical
    )
