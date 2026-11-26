"""Tests for the post-validation action-withhold filter."""

from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.data.schema import DataSchema, FieldSpec
from hypergoal.core.grammar import CategoricalValue, build_prefix_graph
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.hyperpriors.actions.artifacts import (
    build_effective_policy_summary_payload,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionEnvelope,
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    BooleanBounds,
    BooleanTarget,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    NumericBounds,
    NumericTarget,
    OptionCatalogEntry,
    PreferCategorical,
    SetBooleanPrior,
    SetNumericPrior,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.actions.validate import ActionValidationPolicy
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.hyperpriors.effective import (
    EffectivePolicyBuilder,
    apply_generation_proposal,
)
from hypergoal.optimization.hyperpriors.effective.runtime import (
    partition_accepted_actions_for_withhold,
)
from hypergoal.optimization.hyperpriors.effective.types import HyperpriorBuildRequest
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search.state import SearchState
from hypergoal.types import (
    MatrixContinuousDense,
    Target,
    VectorContinuous,
)

pytest.importorskip("jsonschema")

_CHUNK_ID = "tier1.global"
_ALGORITHM_GLOBAL_TARGET = "__ALGORITHM_GLOBAL__"

_VERDICT = PreferCategorical(
    type="PreferCategorical",
    chunk_id=_CHUNK_ID,
    target=_ALGORITHM_GLOBAL_TARGET,
    option_idx=1,
    strength="strong",
    confidence=0.9,
    rationale="Prefer AlgoB globally.",
)
_PARAM_CATEGORICAL = PreferCategorical(
    type="PreferCategorical",
    chunk_id=_CHUNK_ID,
    target="ChoiceA",
    option_idx=1,
    strength="moderate",
    confidence=0.8,
    rationale="Prefer option B.",
)
_PARAM_NUMERIC = SetNumericPrior(
    type="SetNumericPrior",
    chunk_id=_CHUNK_ID,
    target="NumParam",
    mean=5.0,
    dev=1.0,
    strength="moderate",
    confidence=0.8,
    rationale="Center the numeric prior.",
)
_PARAM_BOOLEAN = SetBooleanPrior(
    type="SetBooleanPrior",
    chunk_id=_CHUNK_ID,
    target="BoolParam",
    p_true=0.7,
    strength="weak",
    confidence=0.7,
    rationale="Lean toward enabling the flag.",
)
_ALL_ACTIONS = (_VERDICT, _PARAM_CATEGORICAL, _PARAM_NUMERIC, _PARAM_BOOLEAN)
_PARAMETER_ACTIONS = (_PARAM_CATEGORICAL, _PARAM_NUMERIC, _PARAM_BOOLEAN)


def _make_surface(*, algorithm_family: str = "algorithm_global") -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="r1",
        generation=0,
        created_at_utc="2026-07-31T00:00:00Z",
        strategy="hierarchical",
        chunks=(
            ChunkSpec(
                chunk_id=_CHUNK_ID,
                label="tier1",
                token_budget_hint=0,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id=_CHUNK_ID,
                target=_ALGORITHM_GLOBAL_TARGET,
                target_family=algorithm_family,  # type: ignore[arg-type]
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="AlgoA"),
                    OptionCatalogEntry(option_idx=1, label="AlgoB"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="test", notes="unit-test ordering"
                ),
                bounds=CategoricalBounds(),
            ),
            CategoricalTarget(
                chunk_id=_CHUNK_ID,
                target="ChoiceA",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="A"),
                    OptionCatalogEntry(option_idx=1, label="B"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="test", notes="unit-test ordering"
                ),
                bounds=CategoricalBounds(),
            ),
            NumericTarget(
                chunk_id=_CHUNK_ID,
                target="NumParam",
                kind="numeric",
                bounds=NumericBounds(
                    mean_min=0.0,
                    mean_max=10.0,
                    dev_min=0.0,
                    dev_max=10.0,
                    clamp_min=0.0,
                    clamp_max=10.0,
                ),
            ),
            BooleanTarget(
                chunk_id=_CHUNK_ID,
                target="BoolParam",
                kind="boolean",
                bounds=BooleanBounds(p_true_min=0.0, p_true_max=1.0),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=8,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=2,
            max_resample_retries=3,
        ),
    )


def test_partition_with_no_withhold_returns_input_unchanged() -> None:
    applied, withheld = partition_accepted_actions_for_withhold(
        accepted_actions=_ALL_ACTIONS,
        surface=_make_surface(),
        withhold=None,
    )
    assert applied == _ALL_ACTIONS
    assert withheld == ()


def test_partition_withholds_algorithm_verdicts() -> None:
    applied, withheld = partition_accepted_actions_for_withhold(
        accepted_actions=_ALL_ACTIONS,
        surface=_make_surface(),
        withhold="algorithm-verdicts",
    )
    assert applied == _PARAMETER_ACTIONS
    assert withheld == (_VERDICT,)


def test_partition_withholds_parameter_actions() -> None:
    applied, withheld = partition_accepted_actions_for_withhold(
        accepted_actions=_ALL_ACTIONS,
        surface=_make_surface(),
        withhold="parameter-actions",
    )
    assert applied == (_VERDICT,)
    assert withheld == _PARAMETER_ACTIONS


def test_partition_rejects_algorithm_edge_targets_under_active_withhold() -> None:
    surface = _make_surface(algorithm_family="algorithm_edge")

    with pytest.raises(RuntimeError, match="algorithm_edge"):
        partition_accepted_actions_for_withhold(
            accepted_actions=_ALL_ACTIONS,
            surface=surface,
            withhold="algorithm-verdicts",
        )

    applied, withheld = partition_accepted_actions_for_withhold(
        accepted_actions=_ALL_ACTIONS,
        surface=surface,
        withhold=None,
    )
    assert applied == _ALL_ACTIONS
    assert withheld == ()


def test_partition_rejects_actions_with_unknown_target() -> None:
    unknown = PreferCategorical(
        type="PreferCategorical",
        chunk_id=_CHUNK_ID,
        target="MissingTarget",
        option_idx=0,
        strength="weak",
        confidence=0.5,
        rationale=None,
    )
    with pytest.raises(RuntimeError, match="MissingTarget"):
        partition_accepted_actions_for_withhold(
            accepted_actions=(unknown,),
            surface=_make_surface(),
            withhold="parameter-actions",
        )


def test_target_family_classification_matches_sentinel_convention() -> None:
    """The typed target_family contract and the sentinel string must agree."""

    lookup = _make_surface().target_lookup()
    for action in _ALL_ACTIONS:
        target = lookup[(action.chunk_id, action.target)]
        is_verdict_by_family = (
            isinstance(target, CategoricalTarget)
            and target.target_family == "algorithm_global"
        )
        assert is_verdict_by_family == (action.target == _ALGORITHM_GLOBAL_TARGET)


class _Tunable(AlgorithmBase):
    def __init__(self, *, mode: CategoricalValue("bad", "good") = "bad") -> None:
        self.mode = str(mode)

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


class _DummyRef(DataSourceRef):
    def __init__(self) -> None:
        self.schema = DataSchema(
            fields={
                "x0": FieldSpec(name="x0", semantic_type=MatrixContinuousDense),
                "target": FieldSpec(
                    name="target", semantic_type=Target[VectorContinuous]
                ),
            }
        )

    def load(self) -> object:
        raise RuntimeError("Test fixture does not implement data loading.")


def _discard_generation_telemetry_extension(
    generation: int,
    name: str,
    payload: dict[str, JsonValue],
) -> None:
    _ = generation, name, payload


class _StubGenerator:
    """Minimal HyperpriorBuildRequestProvider over a fixed surface."""

    def __init__(self, *, surface: ActionSurfaceIndex) -> None:
        self._request = HyperpriorBuildRequest(
            surface=surface,
            validation_policy=ActionValidationPolicy(
                partial_acceptance=True, repair_attempts=0
            ),
        )

    def consume_build_request(self, *, generation: int) -> HyperpriorBuildRequest:
        _ = generation
        return self._request


def _make_state(*, run_root: Path, withhold: str | None) -> SearchState:
    graph = build_prefix_graph(
        algorithms=[_Tunable],
        input_types=(MatrixContinuousDense,),
        output_type=VectorContinuous,
        include_target=True,
    )
    objectives = (MetricSpec(name="acc", module="x", maximize=True, signature={}),)
    return SearchState(
        run_id="r1",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(enabled=True, ablation_withhold=withhold),
        hyperpriors_generator=None,
        artifacts_root=run_root / "artifacts",
        hyperpriors_effective_builder=EffectivePolicyBuilder(),
        generations=(),
        generation_telemetry_recorder=_discard_generation_telemetry_extension,
    )


def _make_envelope() -> ActionEnvelope:
    return ActionEnvelope(
        schema_version="hyperpriors.action_envelope.tier1",
        run_id="r1",
        generation=0,
        actions=_ALL_ACTIONS,
        constraints=(),
        notes=None,
    )


def _apply(*, run_root: Path, withhold: str | None):
    surface = _make_surface()
    return apply_generation_proposal(
        state=_make_state(run_root=run_root, withhold=withhold),
        generator=_StubGenerator(surface=surface),
        envelope=_make_envelope(),
        generation=0,
    )


def test_apply_generation_proposal_withholds_verdicts_after_validation(
    tmp_path: Path,
) -> None:
    applied = _apply(run_root=tmp_path, withhold="algorithm-verdicts")

    # Validation semantics are untouched: the verdict is still accepted.
    # (The validator may reorder actions, so compare as sets.)
    assert _VERDICT in applied.validation.accepted_actions
    assert set(applied.validated_envelope.actions) == set(_ALL_ACTIONS)

    diagnostics = applied.build_result.diagnostics
    assert diagnostics.withheld_family == "algorithm-verdicts"
    assert diagnostics.withheld_actions == (_VERDICT,)
    effect_targets = {effect.target for effect in diagnostics.effects}
    assert _ALGORITHM_GLOBAL_TARGET not in effect_targets
    assert effect_targets == {"ChoiceA", "NumParam", "BoolParam"}


def test_apply_generation_proposal_without_withhold_is_a_no_op(
    tmp_path: Path,
) -> None:
    applied = _apply(run_root=tmp_path, withhold=None)

    diagnostics = applied.build_result.diagnostics
    assert diagnostics.withheld_family is None
    assert diagnostics.withheld_actions == ()
    effect_targets = {effect.target for effect in diagnostics.effects}
    assert effect_targets == {
        _ALGORITHM_GLOBAL_TARGET,
        "ChoiceA",
        "NumParam",
        "BoolParam",
    }


def test_summary_payload_withhold_block_round_trips_against_schema(
    tmp_path: Path,
) -> None:
    schema = load_schema("effective_policy_summary.schema.json")
    surface = _make_surface()

    ablated = _apply(run_root=tmp_path / "ablated", withhold="algorithm-verdicts")
    ablated_payload = build_effective_policy_summary_payload(
        surface=surface,
        applied=ablated.build_result.diagnostics,
        created_at_utc="2026-07-31T00:00:00Z",
    )
    validate_payload_against_schema(payload=ablated_payload, schema=schema)
    withhold_block = ablated_payload["withhold"]
    assert isinstance(withhold_block, dict)
    assert withhold_block["family"] == "algorithm-verdicts"
    assert withhold_block["count"] == 1
    (withheld_action,) = withhold_block["actions"]
    assert withheld_action["target"] == _ALGORITHM_GLOBAL_TARGET

    plain = _apply(run_root=tmp_path / "plain", withhold=None)
    plain_payload = build_effective_policy_summary_payload(
        surface=surface,
        applied=plain.build_result.diagnostics,
        created_at_utc="2026-07-31T00:00:00Z",
    )
    validate_payload_against_schema(payload=plain_payload, schema=schema)
    assert plain_payload["withhold"] == {"family": None, "count": 0, "actions": []}
