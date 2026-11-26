"""Typed reasoning plan for one hierarchical generation."""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessmentDecision,
    ClusterAssessmentDecision,
    ExploratoryCluster,
    FocusedCluster,
    ParameterRefinementDecision,
)


@dataclass(frozen=True, slots=True)
class HierarchicalGenerationPlan:
    """Stage outputs collected before deterministic compilation."""

    cluster_decision: ClusterAssessmentDecision
    algorithm_routed_clusters: tuple[FocusedCluster | ExploratoryCluster, ...]
    focused_clusters: tuple[FocusedCluster, ...]
    algorithm_decisions: tuple[AlgorithmAssessmentDecision, ...]
    parameter_decisions: tuple[ParameterRefinementDecision, ...]

    @property
    def algorithm_assessment_summary(self) -> str:
        return _aggregate_cluster_summaries(
            (
                (decision.cluster_id, decision.algorithm_assessment_summary)
                for decision in self.algorithm_decisions
            )
        )

    @property
    def parameter_refinement_summary(self) -> str:
        return _aggregate_cluster_summaries(
            (
                (decision.cluster_id, decision.parameter_refinement_summary)
                for decision in self.parameter_decisions
            )
        )


def _aggregate_cluster_summaries(summaries: tuple[tuple[str, str], ...]) -> str:
    materialized = tuple(summaries)
    if len(materialized) == 0:
        return "No successful clusters."
    ordered = sorted(materialized, key=lambda item: item[0])
    if len(ordered) == 1:
        return ordered[0][1]
    return "\n".join(
        f"cluster.{cluster_id}: {summary}" for cluster_id, summary in ordered
    )
