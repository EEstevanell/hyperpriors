from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.optimization.hyperpriors.actions.apply import (
    apply_actions_to_effective_model,
)
from hypergoal.optimization.hyperpriors.actions.artifacts import (
    build_effective_policy_effects_payload,
    build_effective_policy_summary_payload,
)
from hypergoal.optimization.hyperpriors.actions.errors import (
    HyperpriorsActionPayloadError,
)
from hypergoal.optimization.hyperpriors.actions.proposal_validation import (
    validate_action_confidence,
    validate_boolean_prior_value,
    validate_categorical_option_label,
    validate_numeric_clamp_values,
    validate_numeric_prior_values,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    load_action_envelope_payload,
    load_action_surface_index_payload,
    validate_action_envelope_against_surface,
)
from hypergoal.optimization.hyperpriors.artifacts.io import write_artifact_json
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)

pytest.importorskip("jsonschema")

from hypergoal.core.typesystem import SemanticType


class _X(SemanticType):
    pass


class _Y(SemanticType):
    pass


def _surface_payload(
    *, target: dict[str, object], strategy: str = "single_chunk"
) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.action_surface_index",
        "run_id": "r1",
        "generation": 0,
        "created_at_utc": "2026-04-01T00:00:00Z",
        "strategy": strategy,
        "chunks": [
            {
                "chunk_id": "tier1.global",
                "label": "tier1",
                "token_budget_hint": 0,
                "complexity_weight": 1.0,
            }
        ],
        "targets": [target],
        "budgets": {
            "max_actions": 8,
            "strength_levels": ["weak", "moderate", "strong"],
            "max_constraints": 2,
            "max_resample_retries": 3,
        },
    }


def _categorical_target(
    *,
    target: str,
    labels: list[str],
    target_family: str = "parameter",
) -> dict[str, object]:
    return {
        "chunk_id": "tier1.global",
        "target": target,
        "kind": "categorical",
        "target_family": target_family,
        "n_options": len(labels),
        "option_catalog": [
            {"option_idx": index, "label": label} for index, label in enumerate(labels)
        ],
        "ordering": {
            "catalog_ordering": "test",
            "notes": "unit-test ordering",
        },
        "bounds": {},
    }


def _numeric_target(target: str) -> dict[str, object]:
    return {
        "chunk_id": "tier1.global",
        "target": target,
        "kind": "numeric",
        "bounds": {
            "mean_min": 0.0,
            "mean_max": 10.0,
            "dev_min": 0.0,
            "dev_max": 10.0,
            "clamp_min": 0.0,
            "clamp_max": 10.0,
        },
    }


def _boolean_target(target: str) -> dict[str, object]:
    return {
        "chunk_id": "tier1.global",
        "target": target,
        "kind": "boolean",
        "bounds": {"p_true_min": 0.0, "p_true_max": 1.0},
    }


def test_prefer_categorical_uses_semantic_strength_odds_shift() -> None:
    surface = load_action_surface_index_payload(
        _surface_payload(
            target=_categorical_target(target="ChoiceA", labels=["A", "B"])
        )
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope.tier1",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "ChoiceA",
                    "option_idx": 1,
                    "strength": "strong",
                    "confidence": 0.9,
                    "rationale": "B should dominate the effective policy.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base.set_categorical("ChoiceA", weights=[2.0, 1.0])

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    weights = applied.effective_model.get_categorical("ChoiceA", n_options=2)
    assert weights == pytest.approx((2.0, 6.0))
    effect = applied.effects[0]
    assert effect.requested_strength == "strong"
    assert effect.base_probability == pytest.approx(1.0 / 3.0)
    assert effect.effective_probability == pytest.approx(0.75)
    assert effect.odds_ratio_shift == pytest.approx(6.0)
    assert effect.minimum_effect_achieved is True


def test_numeric_boolean_and_clamp_actions_use_fixed_strength_mapping() -> None:
    surface = load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": "r1",
            "generation": 0,
            "created_at_utc": "2026-04-01T00:00:00Z",
            "strategy": "hierarchical",
            "chunks": [
                {
                    "chunk_id": "tier1.global",
                    "label": "tier1",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": [_numeric_target("Dummy_n"), _boolean_target("Dummy_flag")],
            "budgets": {
                "max_actions": 16,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 2,
                "max_resample_retries": 3,
            },
        }
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "SetNumericPrior",
                    "chunk_id": "tier1.global",
                    "target": "Dummy_n",
                    "mean": 9.0,
                    "dev": 0.5,
                    "strength": "strong",
                    "confidence": 0.8,
                    "rationale": "Push toward the high end.",
                },
                {
                    "type": "SetBooleanPrior",
                    "chunk_id": "tier1.global",
                    "target": "Dummy_flag",
                    "p_true": 0.9,
                    "strength": "moderate",
                    "confidence": 0.7,
                    "rationale": "Favor the true branch.",
                },
                {
                    "type": "ClampNumeric",
                    "chunk_id": "tier1.global",
                    "target": "Dummy_n",
                    "min": 2.0,
                    "max": 6.0,
                    "confidence": 0.6,
                    "rationale": "Keep the search bounded.",
                },
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base.set_numeric("Dummy_n", mean=1.0, dev=2.0)
    base.set_boolean("Dummy_flag", p_true=0.2)

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    numeric = applied.effective_model.get_numeric("Dummy_n")
    boolean = applied.effective_model.get_boolean("Dummy_flag")
    clamp = applied.effective_model.get_numeric_clamp("Dummy_n")
    assert numeric is not None
    # blend = w / (1 + w): strong (w=2) keeps 1/3 of the Base value, moderate (w=1) 1/2.
    assert numeric.mean == pytest.approx(1.0 / 3.0 * 1.0 + 2.0 / 3.0 * 9.0)
    assert numeric.dev == pytest.approx(1.0 / 3.0 * 2.0 + 2.0 / 3.0 * 0.5)
    assert boolean == pytest.approx(0.5 * 0.2 + 0.5 * 0.9)
    assert clamp == pytest.approx((2.0, 6.0))

    numeric_effect = next(
        effect
        for effect in applied.effects
        if effect.effect_kind == "numeric_prior_shift"
    )
    boolean_effect = next(
        effect
        for effect in applied.effects
        if effect.effect_kind == "boolean_prior_shift"
    )
    assert numeric_effect.minimum_effect_achieved is True
    assert boolean_effect.minimum_effect_achieved is True


def test_diversify_numeric_prior_sets_uniform_override_and_sampler_honors_it() -> None:
    surface = load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": "r1",
            "generation": 0,
            "created_at_utc": "2026-04-01T00:00:00Z",
            "strategy": "hierarchical",
            "chunks": [
                {
                    "chunk_id": "tier1.global",
                    "label": "tier1",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": [_numeric_target("Dummy_n")],
            "budgets": {
                "max_actions": 16,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 2,
                "max_resample_retries": 3,
            },
        }
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "DiversifyNumericPrior",
                    "chunk_id": "tier1.global",
                    "target": "Dummy_n",
                    "min": 2.0,
                    "max": 4.0,
                    "strength": "moderate",
                    "confidence": 0.83,
                    "rationale": "Flatten the collapsed region for one generation.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base.set_numeric("Dummy_n", mean=9.0, dev=0.1)

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    assert applied.effective_model.get_numeric_uniform("Dummy_n") == pytest.approx(
        (2.0, 4.0)
    )
    assert applied.effects[0].effect_kind == "numeric_diversify"

    sampler = ModelSampler(applied.effective_model, random_state=7)
    samples = [
        sampler.continuous(min=0.0, max=10.0, handle="Dummy_n") for _ in range(20)
    ]
    assert all(2.0 <= sample <= 4.0 for sample in samples)


def test_validation_rejects_unknown_strength_and_invalid_confidence() -> None:
    surface = load_action_surface_index_payload(
        _surface_payload(
            target=_categorical_target(target="ChoiceA", labels=["A", "B"])
        )
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope.tier1",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "ChoiceA",
                    "option_idx": 0,
                    "strength": "weak",
                    "confidence": 0.4,
                    "rationale": None,
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )

    result = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=ProbabilityModel(),
    )
    assert result.accepted_actions

    with pytest.raises(HyperpriorsSchemaValidationError):
        _ = load_action_envelope_payload(
            {
                "schema_version": "hyperpriors.action_envelope.tier1",
                "run_id": "r1",
                "generation": 0,
                "actions": [
                    {
                        "type": "PreferCategorical",
                        "chunk_id": "tier1.global",
                        "target": "ChoiceA",
                        "option_idx": 0,
                        "strength": "extreme",
                        "confidence": 0.4,
                        "rationale": None,
                    }
                ],
                "constraints": [],
                "notes": None,
            }
        )

    with pytest.raises(HyperpriorsSchemaValidationError):
        _ = load_action_envelope_payload(
            {
                "schema_version": "hyperpriors.action_envelope.tier1",
                "run_id": "r1",
                "generation": 0,
                "actions": [
                    {
                        "type": "PreferCategorical",
                        "chunk_id": "tier1.global",
                        "target": "ChoiceA",
                        "option_idx": 0,
                        "strength": "weak",
                        "confidence": 1.4,
                        "rationale": None,
                    }
                ],
                "constraints": [],
                "notes": None,
            }
        )


def test_stage_local_proposal_validation_helpers_reject_invalid_values() -> None:
    categorical_surface = load_action_surface_index_payload(
        _surface_payload(
            target=_categorical_target(target="ChoiceA", labels=["A", "B"])
        )
    )
    numeric_surface = load_action_surface_index_payload(
        _surface_payload(target=_numeric_target("Dummy_n"))
    )
    boolean_surface = load_action_surface_index_payload(
        _surface_payload(target=_boolean_target("Dummy_flag"))
    )

    categorical_target = categorical_surface.targets[0]
    numeric_target = numeric_surface.targets[0]
    boolean_target = boolean_surface.targets[0]

    assert validate_action_confidence(confidence=0.25) is None
    assert validate_action_confidence(confidence=1.5) is not None
    assert (
        validate_categorical_option_label(target=categorical_target, option_label="C")
        is not None
    )
    assert (
        validate_numeric_prior_values(target=numeric_target, mean=11.0, dev=0.5)
        is not None
    )
    assert (
        validate_numeric_prior_values(target=numeric_target, mean=5.0, dev=11.0)
        is not None
    )
    assert (
        validate_numeric_clamp_values(target=numeric_target, lo=8.0, hi=7.0) is not None
    )
    assert validate_boolean_prior_value(target=boolean_target, p_true=1.2) is not None


def test_algorithm_global_target_accepts_sparse_indices_and_shapes_node_weights() -> (
    None
):
    surface = load_action_surface_index_payload(
        _surface_payload(
            target={
                "chunk_id": "tier1.global",
                "target": "__ALGORITHM_GLOBAL__",
                "kind": "categorical",
                "target_family": "algorithm_global",
                "n_options": 2,
                "option_catalog": [
                    {"option_idx": 32, "label": "LinearSVC"},
                    {"option_idx": 64, "label": "SGDClassifier"},
                ],
                "ordering": {"catalog_ordering": "test", "notes": "unit-test ordering"},
                "bounds": {},
            }
        )
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "__ALGORITHM_GLOBAL__",
                    "option_idx": 64,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Favor SGDClassifier.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base._pipe_node_weight["LinearSVC"] = 1.0
    base._pipe_node_weight["SGDClassifier"] = 1.0

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    assert applied.effective_model.get_pipe_node_weight("LinearSVC") == pytest.approx(
        1.0
    )
    assert applied.effective_model.get_pipe_node_weight(
        "SGDClassifier"
    ) == pytest.approx(3.0)


def test_algorithm_global_target_projects_nested_preferences_into_selector_weights() -> (
    None
):
    surface = load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": "r1",
            "generation": 0,
            "created_at_utc": "2026-04-01T00:00:00Z",
            "strategy": "hierarchical",
            "chunks": [
                {
                    "chunk_id": "tier1.global",
                    "label": "tier1",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": [
                _categorical_target(
                    target="__ALGORITHM_GLOBAL__",
                    labels=["OuterModel", "InnerModelA"],
                    target_family="algorithm_global",
                ),
                _categorical_target(
                    target="OuterModel_inner",
                    labels=["InnerModelA", "InnerModelB"],
                ),
            ],
            "budgets": {
                "max_actions": 8,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 2,
                "max_resample_retries": 3,
            },
        }
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "__ALGORITHM_GLOBAL__",
                    "option_idx": 1,
                    "strength": "moderate",
                    "confidence": 0.8,
                    "rationale": "Favor the nested selector algorithm.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base.set_categorical("OuterModel_inner", weights=[1.0, 1.0])

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    selector_weights = applied.effective_model.get_categorical(
        "OuterModel_inner",
        n_options=2,
    )
    assert selector_weights == pytest.approx((3.0, 1.0))
    assert applied.effective_model.get_pipe_node_weight("InnerModelA") == pytest.approx(
        3.0
    )


def test_parameter_targets_reject_sparse_option_indices() -> None:
    with pytest.raises(HyperpriorsActionPayloadError, match="dense 0..n-1"):
        _ = load_action_surface_index_payload(
            _surface_payload(
                target={
                    "chunk_id": "tier1.global",
                    "target": "LinearSVC_loss",
                    "kind": "categorical",
                    "target_family": "parameter",
                    "n_options": 2,
                    "option_catalog": [
                        {"option_idx": 32, "label": "hinge"},
                        {"option_idx": 64, "label": "squared_hinge"},
                    ],
                    "ordering": {
                        "catalog_ordering": "test",
                        "notes": "unit-test ordering",
                    },
                    "bounds": {},
                }
            )
        )


def test_structure_target_bias_changes_sampling_frequency() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph

    class A(AlgorithmBase):
        def run(self, x: _X) -> _Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    class B(AlgorithmBase):
        def run(self, x: _X) -> _Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    graph = build_prefix_graph(
        algorithms=[A, B],
        input_types=[_X],
        output_type=_Y,
        include_target=False,
    )
    surface = load_action_surface_index_payload(
        _surface_payload(
            target=_categorical_target(
                target="__START__",
                labels=["A", "B"],
                target_family="algorithm_edge",
            )
        )
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope.tier1",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "PreferCategorical",
                    "chunk_id": "tier1.global",
                    "target": "__START__",
                    "option_idx": 0,
                    "strength": "strong",
                    "confidence": 0.9,
                    "rationale": "Favor A from the start node.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=ProbabilityModel(),
    )
    applied = apply_actions_to_effective_model(
        base_model=ProbabilityModel(),
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )
    sampler = ModelSampler(applied.effective_model)

    counts = {"A": 0, "B": 0}
    for _ in range(400):
        pipeline, _trace = sample_pipeline_from_prefix_graph(graph, sampler=sampler)
        counts[pipeline.steps[0].__class__.__name__] += 1

    assert counts["A"] > counts["B"] * 2


def test_effective_policy_artifacts_capture_realized_effects(tmp_path: Path) -> None:
    surface = load_action_surface_index_payload(
        _surface_payload(
            target=_categorical_target(target="ChoiceA", labels=["A", "B"])
        )
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope.tier1",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "AvoidCategorical",
                    "chunk_id": "tier1.global",
                    "target": "ChoiceA",
                    "option_idx": 0,
                    "strength": "moderate",
                    "confidence": 0.7,
                    "rationale": "Reduce the A branch.",
                }
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    base.set_categorical("ChoiceA", weights=[3.0, 1.0])
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    summary = build_effective_policy_summary_payload(
        surface=surface,
        applied=applied,
        created_at_utc="2026-04-01T00:00:00Z",
    )
    effects = build_effective_policy_effects_payload(
        surface=surface,
        applied=applied,
        created_at_utc="2026-04-01T00:00:00Z",
    )
    assert summary["schema_version"] == "hyperpriors.effective_policy_summary"
    assert effects["schema_version"] == "hyperpriors.effective_policy_effects"
    assert summary["strength_counts"] == {"moderate": 1}
    assert effects["effects"][0]["minimum_effect_achieved"] is True

    out_dir = tmp_path / "artifacts"
    write_artifact_json(out_dir / "effective_policy_summary.json", summary)
    write_artifact_json(out_dir / "effective_policy_effects.json", effects)
    assert (out_dir / "effective_policy_summary.json").exists()
    assert (out_dir / "effective_policy_effects.json").exists()


def test_boolean_degenerate_base_produces_finite_odds_ratio() -> None:
    """SetBooleanPrior from a collapsed base (p_true=0.0) must not produce an
    astronomical odds_ratio_shift.  Prior to the _BOOLEAN_EPS fix this produced
    ~1.5e9; after the fix it must be below 1000."""
    surface = load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": "r1",
            "generation": 0,
            "created_at_utc": "2026-04-01T00:00:00Z",
            "strategy": "hierarchical",
            "chunks": [
                {
                    "chunk_id": "tier1.global",
                    "label": "tier1",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": [_boolean_target("NltkPreprocessedVectorizer_lowercase")],
            "budgets": {
                "max_actions": 4,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 2,
                "max_resample_retries": 3,
            },
        }
    )
    envelope = load_action_envelope_payload(
        {
            "schema_version": "hyperpriors.action_envelope",
            "run_id": "r1",
            "generation": 0,
            "actions": [
                {
                    "type": "SetBooleanPrior",
                    "chunk_id": "tier1.global",
                    "target": "NltkPreprocessedVectorizer_lowercase",
                    "p_true": 0.6,
                    "strength": "moderate",
                    "confidence": 0.7,
                    "rationale": "Lowercase improves text normalization.",
                },
            ],
            "constraints": [],
            "notes": None,
        }
    )
    base = ProbabilityModel()
    # Collapsed degenerate base — p_true driven to 0.0 by PGE.
    base.set_boolean("NltkPreprocessedVectorizer_lowercase", p_true=0.0)

    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(partial_acceptance=True, repair_attempts=0),
        base_model=base,
    )
    applied = apply_actions_to_effective_model(
        base_model=base,
        surface=surface,
        accepted_actions=validation.accepted_actions,
    )

    boolean_effect = next(
        effect
        for effect in applied.effects
        if effect.effect_kind == "boolean_prior_shift"
    )
    assert boolean_effect.odds_ratio_shift is not None
    assert boolean_effect.odds_ratio_shift < 1000, (
        f"odds_ratio_shift={boolean_effect.odds_ratio_shift} exceeds 1000; "
        "boolean degenerate-base fix may be broken."
    )
