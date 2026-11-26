"""Compiler contract tests for Hyperpriors action payload emitters."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import (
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
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    ActionValidationPolicy,
    load_action_envelope_payload,
    validate_action_envelope_against_surface,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.compiler import (
    compile_hierarchical_action_envelope_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessment,
    AlgorithmAssessmentDecision,
    BooleanPriorActionProposal,
    CategoricalParameterActionProposal,
    ClampNumericActionProposal,
    FocusedCluster,
    NumericPriorActionProposal,
    ParameterRefinementDecision,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.compiler import (
    compile_tier1_action_candidates_from_resolved_claims,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.generator import (
    _resolve_label_actions_to_canonical_envelope,
)


def test_hierarchical_compiler_emits_dsl_valid_payloads_for_all_action_families() -> None:
    surface = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-1",
        generation=3,
        created_at_utc="2026-04-04T00:00:00Z",
        strategy="hierarchical",
        chunks=(
            ChunkSpec(
                chunk_id="algorithms",
                label="Algorithms",
                token_budget_hint=64,
                complexity_weight=1.0,
            ),
            ChunkSpec(
                chunk_id="params",
                label="Parameters",
                token_budget_hint=128,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="algorithms",
                target="__ALGORITHM_GLOBAL__",
                target_family="algorithm_global",
                kind="categorical",
                n_options=1,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="LogisticRegression"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="fixed",
                    notes="Deterministic order for tests.",
                ),
                bounds=CategoricalBounds(),
            ),
            CategoricalTarget(
                chunk_id="params",
                target="LogisticRegression_penalty",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="l1"),
                    OptionCatalogEntry(option_idx=1, label="l2"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="fixed",
                    notes="Deterministic order for tests.",
                ),
                bounds=CategoricalBounds(),
            ),
            NumericTarget(
                chunk_id="params",
                target="LogisticRegression_C",
                kind="numeric",
                bounds=NumericBounds(
                    mean_min=0.1,
                    mean_max=10.0,
                    dev_min=0.01,
                    dev_max=2.0,
                    clamp_min=0.1,
                    clamp_max=10.0,
                ),
            ),
            BooleanTarget(
                chunk_id="params",
                target="LogisticRegression_fit_intercept",
                kind="boolean",
                bounds=BooleanBounds(p_true_min=0.0, p_true_max=1.0),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=8,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )

    compiled = compile_hierarchical_action_envelope_payload(
        run_id=surface.run_id,
        generation=surface.generation,
        final_surface=surface,
        algorithm_routed_clusters=(
            FocusedCluster(
                cluster_id="cluster-1",
                priority_ratio=1.0,
                rationale="Single cluster for contract coverage.",
                algorithm_quota=1,
                parameter_quota=4,
            ),
        ),
        focused_clusters=(
            FocusedCluster(
                cluster_id="cluster-1",
                priority_ratio=1.0,
                rationale="Single cluster for contract coverage.",
                algorithm_quota=1,
                parameter_quota=4,
            ),
        ),
        algorithm_decisions=(
            AlgorithmAssessmentDecision(
                reasoning="Exploit the strongest classifier.",
                cluster_id="cluster-1",
                algorithm_assessments=(
                    AlgorithmAssessment(
                        algorithm_id="LogisticRegression",
                        verdict="exploit",
                        strength="moderate",
                        confidence=0.91,
                        rationale="Consistent best performer.",
                    ),
                ),
                algorithm_assessment_summary="Promote LogisticRegression.",
                confidence=0.91,
            ),
        ),
        parameter_decisions=(
            ParameterRefinementDecision(
                reasoning="Cover every Stage-3 action family once.",
                cluster_id="cluster-1",
                actions=(
                    CategoricalParameterActionProposal(
                        action_type="PreferCategorical",
                        target="LogisticRegression_penalty",
                        option_label="l2",
                        strength="strong",
                        confidence=0.88,
                        rationale="Best observed option.",
                    ),
                    NumericPriorActionProposal(
                        action_type="SetNumericPrior",
                        target="LogisticRegression_C",
                        mean=1.5,
                        dev=0.25,
                        strength="moderate",
                        confidence=0.84,
                        rationale="Keep sampling around the stable basin.",
                    ),
                    ClampNumericActionProposal(
                        action_type="ClampNumeric",
                        target="LogisticRegression_C",
                        lo=0.5,
                        hi=4.0,
                        confidence=0.82,
                        rationale="Exclude clearly unstable extremes.",
                    ),
                    BooleanPriorActionProposal(
                        action_type="SetBooleanPrior",
                        target="LogisticRegression_fit_intercept",
                        p_true=0.9,
                        strength="weak",
                        confidence=0.73,
                        rationale="Nudge toward the observed stable branch.",
                    ),
                ),
                rejected_actions=(),
                coerced_actions=(),
                parameter_refinement_summary="All action families emitted once.",
                confidence=0.86,
            ),
        ),
    )

    envelope_payload = compiled.envelope_payload
    assert [action["type"] for action in envelope_payload["actions"]] == [
        "PreferCategorical",
        "PreferCategorical",
        "SetNumericPrior",
        "ClampNumeric",
        "SetBooleanPrior",
    ]
    clamp_action = next(
        action for action in envelope_payload["actions"] if action["type"] == "ClampNumeric"
    )
    assert clamp_action["min"] == 0.5
    assert clamp_action["max"] == 4.0
    assert "lo" not in clamp_action
    assert "hi" not in clamp_action

    envelope = load_action_envelope_payload(envelope_payload)
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(
            partial_acceptance=False,
            repair_attempts=0,
            allow_constraints=False,
        ),
        base_model=None,
    )
    assert len(validation.accepted_actions) == 5
    assert validation.rejected_actions == ()


def test_single_chunk_compiler_and_canonicalizer_align_for_algorithm_actions() -> None:
    surface_payload = {
        "schema_version": "hyperpriors.action_surface_index",
        "run_id": "run-1",
        "generation": 5,
        "created_at_utc": "2026-04-04T00:00:00Z",
        "strategy": "single_chunk",
        "chunks": [
            {
                "chunk_id": "tier1.global",
                "label": "Tier1",
                "token_budget_hint": 128,
                "complexity_weight": 1.0,
            }
        ],
        "targets": [
            {
                "chunk_id": "tier1.global",
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "kind": "categorical",
                "option_catalog": [
                    {"option_idx": 0, "label": "AlgA"},
                    {"option_idx": 1, "label": "AlgB"},
                    {"option_idx": 2, "label": "AlgC"},
                ],
            },
        ],
        "budgets": {
            "max_actions": 3,
            "strength_levels": ["weak", "moderate", "strong"],
            "max_constraints": 0,
            "max_resample_retries": 0,
        },
    }

    compiled_candidates = compile_tier1_action_candidates_from_resolved_claims(
        run_id="run-1",
        generation=5,
        surface_payload=surface_payload,
        resolved_exploit_claims=[
            {
                "target": "AlgA",
                "option_idx": 0,
                "advice": {"type": "PreferCategorical"},
                "strength": "moderate",
                "confidence": 0.8,
                "rationale": "Lean into the best supported algorithm.",
                "claim_ref": "EXP-01",
                "support_class": "supported",
                "positive_hits": 3,
                "negative_hits": 0,
            }
        ],
        resolved_explore_claims=[
            {
                "target": "AlgB",
                "option_idx": 1,
                "advice": {"type": "AvoidCategorical"},
                "strength": "weak",
                "confidence": 0.7,
                "novelty_reason": "Hold back a weak branch while exploring alternatives.",
                "rationale": "Reduce exposure to the noisier branch.",
                "claim_ref": "EXR-01",
                "support_class": "inconclusive",
                "positive_hits": 0,
                "negative_hits": 1,
            }
        ],
    )

    assert {action["type"] for action in compiled_candidates["actions"]} == {
        "PreferCategorical",
        "AvoidCategorical",
    }
    assert all(action["option_label"] is None for action in compiled_candidates["actions"])

    canonical_payload, rejected = _resolve_label_actions_to_canonical_envelope(
        run_id="run-1",
        generation=5,
        candidate_payload=compiled_candidates,
        surface_payload=surface_payload,
        claim_ref_support_map={
            "EXP-01": "supported",
            "EXR-01": "inconclusive",
        },
    )
    assert rejected == ()

    surface = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-1",
        generation=5,
        created_at_utc="2026-04-04T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id="tier1.global",
                label="Tier1",
                token_budget_hint=128,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="tier1.global",
                target="__ALGORITHM_GLOBAL__",
                target_family="algorithm_global",
                kind="categorical",
                n_options=3,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="AlgA"),
                    OptionCatalogEntry(option_idx=1, label="AlgB"),
                    OptionCatalogEntry(option_idx=2, label="AlgC"),
                ),
                ordering=TargetOrdering(
                    catalog_ordering="fixed",
                    notes="Deterministic order for tests.",
                ),
                bounds=CategoricalBounds(),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=3,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )
    envelope = load_action_envelope_payload(canonical_payload)
    validation = validate_action_envelope_against_surface(
        envelope=envelope,
        surface=surface,
        policy=ActionValidationPolicy(
            partial_acceptance=False,
            repair_attempts=0,
            allow_constraints=False,
        ),
        base_model=None,
    )
    assert len(validation.accepted_actions) == 2
    assert validation.rejected_actions == ()
