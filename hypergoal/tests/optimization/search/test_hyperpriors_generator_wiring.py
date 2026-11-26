"""Wiring tests for Hyperpriors generator resolution.

Tier-1 contract: the Hyperpriors generator is resolved once per run in runtime wiring and stored
on SearchState. The PGE generation loop must not call resolve_strategy(...) per generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import uuid

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.pipeline import Pipeline
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.actions import ActionValidationPolicy
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionEnvelope,
    PreferCategorical,
)
from hypergoal.optimization.hyperpriors.effective import (
    HyperpriorBuildRequest,
    EffectivePolicyBuilder,
)
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import GenerationState, SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.types import MatrixContinuousDense, VectorContinuous


class _Algo(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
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
        _ = pipeline, data, objectives, observables, evaluation_seq
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(1.0,),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


class _TrackingHyperpriorsGenerator:
    def __init__(self, *, emit_effective_action: bool = False) -> None:
        self.calls: list[int] = []
        self._run_ids: dict[int, str] = {}
        self._emit_effective_action = emit_effective_action

    def propose(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
    ) -> ActionEnvelope:
        self.calls.append(int(generation))
        self._run_ids[int(generation)] = state.run_id
        _ = gen_state
        return ActionEnvelope(
            schema_version="hyperpriors.action_envelope.tier1",
            run_id=state.run_id,
            generation=int(generation),
            actions=(
                ()
                if not self._emit_effective_action
                else (
                    PreferCategorical(
                        type="PreferCategorical",
                        chunk_id="tier1.global",
                        target="__ALGORITHM_GLOBAL__",
                        option_idx=0,
                        strength="moderate",
                        confidence=1.0,
                        rationale="test effective sampling",
                    ),
                )
            ),
            constraints=(),
            notes="stub",
        )

    def consume_build_request(self, *, generation: int) -> HyperpriorBuildRequest:
        return HyperpriorBuildRequest(
            surface=_empty_surface(
                run_id=self._run_ids[int(generation)],
                generation=generation,
                include_algorithm_target=self._emit_effective_action,
            ),
            validation_policy=ActionValidationPolicy(partial_acceptance=True),
        )


class _BrokenHyperpriorsGenerator:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def propose(
        self,
        state: SearchState,
        gen_state: GenerationState,
        generation: int,
    ) -> ActionEnvelope:
        _ = gen_state
        self.calls.append(int(generation))
        return ActionEnvelope(
            schema_version="hyperpriors.action_envelope.tier1",
            run_id=state.run_id,
            generation=int(generation),
            actions=(),
            constraints=(),
            notes="broken",
        )


def _empty_surface(
    *, run_id: str, generation: int, include_algorithm_target: bool = False
) -> object:
    from hypergoal.optimization.hyperpriors.actions.validate import (
        load_action_surface_index_payload,
    )

    return load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": run_id,
            "generation": int(generation),
            "created_at_utc": "2026-03-31T00:00:00Z",
            "strategy": "single_chunk",
            "chunks": [
                {
                    "chunk_id": "tier1.global",
                    "label": "tier1",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": (
                []
                if not include_algorithm_target
                else [
                    {
                        "chunk_id": "tier1.global",
                        "target": "__ALGORITHM_GLOBAL__",
                        "target_family": "algorithm_global",
                        "kind": "categorical",
                        "n_options": 1,
                        "option_catalog": [{"option_idx": 0, "label": "_Algo"}],
                        "ordering": {"catalog_ordering": "canonical", "notes": "test"},
                        "bounds": {},
                    }
                ]
            ),
            "budgets": {
                "max_actions": 8,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 2,
                "max_resample_retries": 0,
            },
        }
    )


def _artifacts_root(run_id: str) -> Path:
    return (
        Path("/tmp/hypergoal-tests/search/test_hyperpriors_generator_wiring") / run_id
    )


def test_pge_search_does_not_resolve_strategy_in_generation_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PGE must use SearchState.hyperpriors_generator instead of resolve_strategy(...)."""

    import hypergoal.optimization.hyperpriors.strategies as strategies

    def _fail_resolve_strategy(
        *args: object, **kwargs: object
    ) -> object:  # noqa: ARG001
        raise AssertionError(
            "resolve_strategy() must not be called from the generation loop."
        )

    monkeypatch.setattr(strategies, "resolve_strategy", _fail_resolve_strategy)

    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    generator = _TrackingHyperpriorsGenerator()
    config = HyperpriorsConfig(enabled=True, audit_enabled=False)
    state = SearchState(
        run_id="wiring-test",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=config,
        hyperpriors_generator=generator,
        artifacts_root=_artifacts_root("wiring-test"),
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
    )

    final_state = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        random_state=0,
    ).run_state(state, _PassEvaluator(), max_generations=2)

    assert final_state.generations, "Sanity: search should produce generations."
    assert generator.calls == [0, 1]


def test_pge_search_marks_empty_plan_sampling_as_hyperpriors_effective() -> None:
    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    generator = _TrackingHyperpriorsGenerator()
    state = SearchState(
        run_id="empty-plan-effective",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=True, audit_enabled=False),
        hyperpriors_generator=generator,
        artifacts_root=_artifacts_root("empty-plan-effective"),
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
    )

    final_state = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        random_state=0,
    ).run_state(state, _PassEvaluator(), max_generations=1)

    evidence = [item for gen in final_state.generations for item in gen.evidence]
    assert evidence
    assert {item.source for item in evidence} == {"hyperpriors_effective"}


def test_pge_search_uses_effective_sampling_when_effective_plan_exists() -> None:
    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    generator = _TrackingHyperpriorsGenerator(emit_effective_action=True)
    state = SearchState(
        run_id="non-empty-plan-effective",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=True, audit_enabled=False),
        hyperpriors_generator=generator,
        artifacts_root=_artifacts_root("non-empty-plan-effective"),
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
    )

    final_state = PGESearch(
        population_size=2,
        selection_ratio=1.0,
        epsilon_greed=0.0,
        random_state=0,
    ).run_state(state, _PassEvaluator(), max_generations=1)

    evidence = [item for gen in final_state.generations for item in gen.evidence]
    assert evidence
    assert {item.source for item in evidence} == {"hyperpriors_effective"}


def test_pge_search_rejects_broken_hyperpriors_generator() -> None:
    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    generator = _BrokenHyperpriorsGenerator()
    state = SearchState(
        run_id="broken-generator",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=True, audit_enabled=False),
        hyperpriors_generator=generator,
        artifacts_root=_artifacts_root("broken-generator"),
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
    )

    with pytest.raises(
        RuntimeError,
        match="Hyperpriors generator must provide a per-generation build request",
    ):
        PGESearch(
            population_size=2,
            selection_ratio=1.0,
            epsilon_greed=0.0,
            random_state=0,
        ).run_state(state, _PassEvaluator(), max_generations=1)

    assert generator.calls == [0]


def test_search_state_generation_telemetry_extension_requires_runtime_wiring() -> None:
    graph = build_prefix_graph(
        algorithms=[_Algo],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    state = SearchState(
        run_id="telemetry-wiring-required",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=True, audit_enabled=False),
        hyperpriors_generator=_TrackingHyperpriorsGenerator(),
        artifacts_root=_artifacts_root("telemetry-wiring-required"),
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
    )

    with pytest.raises(RuntimeError, match="generation_telemetry_recorder"):
        state.record_generation_telemetry_extension(
            generation=0,
            name="hyperpriors",
            payload={"backend": "heuristic", "analysis_call_count": 1},
        )
