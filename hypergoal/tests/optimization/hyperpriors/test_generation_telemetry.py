from __future__ import annotations

from hypergoal.optimization.hyperpriors.strategies.single_chunk.artifacts.telemetry import (
    build_single_chunk_generation_telemetry,
)


def test_build_single_chunk_generation_telemetry_emits_compact_reasoning_summary() -> (
    None
):
    payload = build_single_chunk_generation_telemetry(
        backend="llm",
        surface_payload={
            "targets": [
                {
                    "target": "__ALGORITHM_GLOBAL__",
                    "kind": "categorical",
                    "target_family": "algorithm_global",
                    "option_catalog": [
                        {"option_idx": 0, "label": "AlgA"},
                        {"option_idx": 1, "label": "AlgB"},
                        {"option_idx": 2, "label": "AlgC"},
                    ],
                },
            ]
        },
        analysis_payload={
            "resolved_exploit_claims": [
                {
                    "target": "AlgA",
                    "option_idx": 0,
                    "claim_ref": "EXP-01",
                    "advice": {"type": "PreferCategorical"},
                    "support_class": "supported",
                },
                {
                    "target": "AlgB",
                    "option_idx": 1,
                    "claim_ref": "EXP-02",
                    "advice": {"type": "AvoidCategorical"},
                    "support_class": "contradicted",
                },
            ],
            "resolved_explore_claims": [
                {
                    "target": "AlgC",
                    "option_idx": 2,
                    "claim_ref": "EXR-01",
                    "advice": {"type": "PreferCategorical"},
                    "support_class": "inconclusive",
                }
            ],
        },
        compile_report={
            "analysis_claims_total": 3,
            "contradicted_exploit_claims_filtered_total": 1,
            "supported_claim_usage_ratio": 0.5,
        },
        proposed_envelope_payload={
            "actions": [
                {
                    "type": "PreferCategorical",
                    "target": "AlgA",
                },
                {
                    "type": "AvoidCategorical",
                    "target": "AlgB",
                },
            ]
        },
        llm_response_meta={
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
            },
            "request_count": 3,
            "retry_count": 2,
            "parse_success": True,
            "validation_success": True,
            "provider_error_count": None,
            "latency_ms": None,
        },
    )

    assert payload["backend"] == "llm"
    assert payload["analysis_call_count"] == 1
    assert payload["analysis_claims_total"] == 3
    assert payload["exploit_claim_count"] == 2
    assert payload["explore_claim_count"] == 1
    assert payload["supported_claim_count"] == 1
    assert payload["contradicted_claim_count"] == 1
    assert payload["inconclusive_claim_count"] == 1
    assert payload["avoid_claim_count"] == 1
    assert payload["parameter_claim_count"] == 0
    assert payload["algorithm_claim_count"] == 3
    assert payload["compiled_action_count"] == 2
    assert payload["compiled_avoid_count"] == 1
    assert payload["filtered_contradicted_exploit_count"] == 1
    assert payload["supported_claim_usage_ratio"] == 0.5

    llm = payload["llm"]
    assert llm == {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "request_count": 3,
        "retry_count": 2,
        "parse_success": True,
        "validation_success": True,
        "provider_error_count": None,
        "latency_ms": None,
    }
