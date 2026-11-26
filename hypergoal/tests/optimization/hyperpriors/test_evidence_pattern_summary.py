from __future__ import annotations

from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.evidence_pattern_summary import (
    build_evidence_pattern_summary,
)


def test_evidence_pattern_summary_renders_typed_negative_categories() -> None:
    summary = build_evidence_pattern_summary(
        evidence_packet={
            "decision_support": [
                {
                    "target": "Tunable_mode",
                    "option_idx": 1,
                    "pattern_text": "Tunable_mode=good",
                    "positive_hits": 3,
                    "performance_negative_hits": 0,
                    "feasibility_negative_hits": 0,
                    "runtime_negative_hits": 0,
                },
                {
                    "target": "Tunable_mode",
                    "option_idx": 0,
                    "pattern_text": "Tunable_mode=bad",
                    "positive_hits": 0,
                    "performance_negative_hits": 2,
                    "feasibility_negative_hits": 0,
                    "runtime_negative_hits": 0,
                },
                {
                    "target": "SVC_dual",
                    "option_idx": 1,
                    "pattern_text": "SVC_dual=True",
                    "positive_hits": 0,
                    "performance_negative_hits": 0,
                    "feasibility_negative_hits": 2,
                    "runtime_negative_hits": 0,
                },
                {
                    "target": "HugeMatrix",
                    "option_idx": 4,
                    "pattern_text": "HugeMatrix=max_dense",
                    "positive_hits": 0,
                    "performance_negative_hits": 0,
                    "feasibility_negative_hits": 0,
                    "runtime_negative_hits": 2,
                },
            ]
        },
        max_patterns_per_bucket=3,
    )

    assert "Positive patterns:" in summary
    assert "Performance-negative patterns:" in summary
    assert "Feasibility-negative patterns:" in summary
    assert "Runtime-negative patterns:" in summary
    assert "Tunable_mode=good" in summary
    assert "Tunable_mode=bad" in summary
    assert "SVC_dual=True" in summary
    assert "HugeMatrix=max_dense" in summary


def test_evidence_pattern_summary_handles_empty_support_rows() -> None:
    summary = build_evidence_pattern_summary(
        evidence_packet={"decision_support": []},
        max_patterns_per_bucket=5,
    )

    assert "No repeated bindable evidence patterns were found." in summary
