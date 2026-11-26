from __future__ import annotations

from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.llm import (
    _classify_claim_support,
)


def test_support_class_total_hits_zero_is_inconclusive() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=0,
        performance_negative_hits=0,
        feasibility_negative_hits=0,
        runtime_negative_hits=0,
    ) == ("inconclusive", "none")


def test_prefer_claim_positive_dominant_is_supported() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=2,
        performance_negative_hits=1,
        feasibility_negative_hits=0,
        runtime_negative_hits=0,
    ) == ("supported", "positive_dominant")


def test_prefer_claim_performance_negative_dominant_is_contradicted() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=1,
        performance_negative_hits=2,
        feasibility_negative_hits=0,
        runtime_negative_hits=0,
    ) == ("contradicted", "performance_negative_dominant")


def test_avoid_claim_negative_dominant_is_supported() -> None:
    assert _classify_claim_support(
        advice_type="AvoidCategorical",
        positive_hits=0,
        performance_negative_hits=2,
        feasibility_negative_hits=0,
        runtime_negative_hits=0,
    ) == ("supported", "performance_negative_dominant")


def test_repeated_runtime_failures_are_eligible_negative_evidence() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=0,
        performance_negative_hits=0,
        feasibility_negative_hits=0,
        runtime_negative_hits=2,
    ) == ("contradicted", "runtime_negative_repeated")


def test_single_runtime_failure_is_not_enough_to_contradict() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=0,
        performance_negative_hits=0,
        feasibility_negative_hits=0,
        runtime_negative_hits=1,
    ) == ("inconclusive", "isolated_runtime_negative")


def test_repeated_feasibility_failures_are_eligible_negative_evidence() -> None:
    assert _classify_claim_support(
        advice_type="PreferCategorical",
        positive_hits=0,
        performance_negative_hits=0,
        feasibility_negative_hits=2,
        runtime_negative_hits=0,
    ) == ("contradicted", "feasibility_negative_repeated")


def test_tied_directional_evidence_is_inconclusive() -> None:
    assert _classify_claim_support(
        advice_type="AvoidCategorical",
        positive_hits=2,
        performance_negative_hits=2,
        feasibility_negative_hits=0,
        runtime_negative_hits=0,
    ) == ("inconclusive", "tie")
