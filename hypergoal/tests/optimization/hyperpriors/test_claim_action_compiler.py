from __future__ import annotations

from hypergoal.optimization.hyperpriors.strategies.single_chunk.compiler import (
    compile_tier1_action_candidates_from_resolved_claims,
)


def _surface_payload(*, max_actions: int) -> dict[str, object]:
    # Minimal Tier-1 surface payload for deterministic compiler tests.
    return {
        "schema_version": "hyperpriors.action_surface_index",
        "run_id": "t",
        "generation": 0,
        "strategy": "single_chunk",
        "targets": [
            {
                "chunk_id": "tier1.global",
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "kind": "categorical",
                "n_options": 2,
                "option_catalog": [
                    {"option_idx": 0, "label": "AlgA"},
                    {"option_idx": 1, "label": "AlgB"},
                ],
                "bounds": {},
            },
        ],
        "budgets": {
            "max_actions": int(max_actions),
            "strength_levels": ["weak", "moderate", "strong"],
        },
    }


def test_exploit_preserves_emitted_strength() -> None:
    surface = _surface_payload(max_actions=1)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[
            {
                "bucket": "exploit",
                "target": "AlgA",
                "option_idx": 0,
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "claim_ref": "EXP-01",
                "support_class": "inconclusive",
                "confidence": 0.8,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            }
        ],
        resolved_explore_claims=[],
    )
    action = compiled["actions"][0]
    assert action["strength"] == "strong"
    assert action["confidence"] == 0.8


def test_supported_exploit_avoid_preserves_advice_type() -> None:
    surface = _surface_payload(max_actions=1)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[
            {
                "bucket": "exploit",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXP-01",
                "advice": {"type": "AvoidCategorical"},
                "strength": "moderate",
                "support_class": "supported",
                "confidence": 0.8,
                "positive_hits": 0,
                "negative_hits": 3,
                "total_hits": 3,
            }
        ],
        resolved_explore_claims=[],
    )
    action = compiled["actions"][0]
    assert action["type"] == "AvoidCategorical"


def test_contradicted_exploit_prefer_is_filtered() -> None:
    surface = _surface_payload(max_actions=1)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[
            {
                "bucket": "exploit",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXP-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "support_class": "contradicted",
                "confidence": 0.8,
                "positive_hits": 0,
                "negative_hits": 3,
                "total_hits": 3,
            }
        ],
        resolved_explore_claims=[],
    )
    assert compiled["actions"] == []


def test_supported_exploit_ranks_above_inconclusive_exploit() -> None:
    surface = _surface_payload(max_actions=1)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[
            {
                "bucket": "exploit",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXP-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "weak",
                "support_class": "supported",
                "confidence": 0.2,
                "positive_hits": 2,
                "negative_hits": 0,
                "total_hits": 2,
            },
            {
                "bucket": "exploit",
                "target": "AlgB",
                "option_idx": 1,
                "claim_ref": "EXP-02",
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "support_class": "inconclusive",
                "confidence": 0.9,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            },
        ],
        resolved_explore_claims=[],
    )

    action = compiled["actions"][0]
    assert action["type"] == "PreferCategorical"
    assert action["target"] == "AlgA"
    assert action["strength"] == "weak"
    assert action["confidence"] == 0.2
    assert action["source_claim_ref"] == "EXP-01"
    # Rationale preserves LLM text (empty here) plus evidence annotation.
    assert "EXP-01" in action["rationale"]
    assert "supported" in action["rationale"]
    assert "+2/-0" in action["rationale"]


def test_explore_preserves_emitted_strength() -> None:
    surface = _surface_payload(max_actions=1)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[],
        resolved_explore_claims=[
            {
                "bucket": "explore",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXR-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "support_class": "supported",
                "confidence": 0.8,
                "positive_hits": 1,
                "negative_hits": 1,
                "total_hits": 2,
            }
        ],
    )
    action = compiled["actions"][0]
    assert action["strength"] == "strong"
    assert action["confidence"] == 0.8


def test_explore_slot_is_reserved_when_available() -> None:
    surface = _surface_payload(max_actions=2)
    compiled = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[],
        resolved_explore_claims=[
            {
                "bucket": "explore",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXR-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "moderate",
                "support_class": "inconclusive",
                "confidence": 0.9,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            },
            {
                "bucket": "explore",
                "target": "AlgB",
                "option_idx": 1,
                "claim_ref": "EXR-02",
                "advice": {"type": "PreferCategorical"},
                "strength": "weak",
                "support_class": "inconclusive",
                "confidence": 0.8,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            },
        ],
    )
    assert len(compiled["actions"]) == 2
    assert any(a["source_claim_ref"] == "EXR-01" for a in compiled["actions"])


def test_strength_is_independent_of_confidence() -> None:
    surface = _surface_payload(max_actions=1)
    compiled_low = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[],
        resolved_explore_claims=[
            {
                "bucket": "explore",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXR-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "support_class": "inconclusive",
                "confidence": 0.01,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            }
        ],
    )
    compiled_high = compile_tier1_action_candidates_from_resolved_claims(
        run_id="t",
        generation=0,
        surface_payload=surface,
        resolved_exploit_claims=[],
        resolved_explore_claims=[
            {
                "bucket": "explore",
                "target": "AlgA",
                "option_idx": 0,
                "claim_ref": "EXR-01",
                "advice": {"type": "PreferCategorical"},
                "strength": "strong",
                "support_class": "inconclusive",
                "confidence": 0.99,
                "positive_hits": 0,
                "negative_hits": 0,
                "total_hits": 0,
            }
        ],
    )
    assert compiled_low["actions"][0]["strength"] == "strong"
    assert compiled_low["actions"][0]["confidence"] == 0.01
    assert compiled_high["actions"][0]["strength"] == "strong"
    assert compiled_high["actions"][0]["confidence"] == 0.99
