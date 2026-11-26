"""Quota allocation and deterministic overflow ordering for hierarchical hyperpriors."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    FocusedCluster,
)


@dataclass(frozen=True, slots=True)
class FocusedClusterInput:
    cluster_id: str
    priority_ratio: float
    rationale: str


def allocate_cluster_quotas(
    *,
    focused_clusters: tuple[FocusedClusterInput, ...],
    max_algorithm_actions: int,
    max_parameter_actions: int,
) -> tuple[FocusedCluster, ...]:
    """Allocate algorithm and parameter quotas by seeded floor-based residual splits."""

    if len(focused_clusters) == 0:
        raise HierarchicalStageValidationError(
            "Hierarchical cluster assessment must focus at least one cluster.",
        )

    _validate_priority_ratios(focused_clusters)
    algorithm_quotas = _allocate_family_quotas(
        focused_clusters=focused_clusters,
        family_budget=max_algorithm_actions,
        family_name="max_algorithm_actions",
    )
    parameter_quotas = _allocate_family_quotas(
        focused_clusters=focused_clusters,
        family_budget=max_parameter_actions,
        family_name="max_parameter_actions",
    )
    return tuple(
        FocusedCluster(
            cluster_id=cluster.cluster_id,
            priority_ratio=cluster.priority_ratio,
            rationale=cluster.rationale,
            algorithm_quota=algorithm_quotas[cluster.cluster_id],
            parameter_quota=parameter_quotas[cluster.cluster_id],
        )
        for cluster in sorted(focused_clusters, key=lambda item: item.cluster_id)
    )


def verdict_priority(verdict: str) -> int:
    order = {
        "avoid": 0,
        "exploit": 1,
        "rescue": 2,
        "explore": 3,
    }
    return order.get(verdict, 99)


def _validate_priority_ratios(
    focused_clusters: tuple[FocusedClusterInput, ...],
) -> None:
    total = 0.0
    seen: set[str] = set()
    for cluster in focused_clusters:
        if cluster.cluster_id in seen:
            raise HierarchicalStageValidationError(
                "Cluster assessment returned duplicate focused cluster IDs.",
                details={"cluster_id": cluster.cluster_id},
            )
        seen.add(cluster.cluster_id)
        if not 0.0 <= cluster.priority_ratio <= 1.0:
            raise HierarchicalStageValidationError(
                "Focused cluster priority_ratio must be within [0.0, 1.0].",
                details={
                    "cluster_id": cluster.cluster_id,
                    "priority_ratio": cluster.priority_ratio,
                },
            )
        total += cluster.priority_ratio
    if abs(total - 1.0) > 1e-6:
        raise HierarchicalStageValidationError(
            "Focused cluster priority_ratio values must sum to 1.0.",
            details={"priority_ratio_sum": total},
        )


def _allocate_family_quotas(
    *,
    focused_clusters: tuple[FocusedClusterInput, ...],
    family_budget: int,
    family_name: str,
) -> dict[str, int]:
    if family_budget < len(focused_clusters):
        raise HierarchicalStageValidationError(
            "Focused clusters exceed the available budget family.",
            details={
                "family_name": family_name,
                "family_budget": family_budget,
                "n_focused_clusters": len(focused_clusters),
            },
        )

    quotas = {cluster.cluster_id: 1 for cluster in focused_clusters}
    residual_budget = family_budget - len(focused_clusters)
    if residual_budget == 0:
        return quotas

    remainders: list[tuple[float, str]] = []
    for cluster in focused_clusters:
        raw_quota = cluster.priority_ratio * residual_budget
        base_quota = floor(raw_quota)
        quotas[cluster.cluster_id] += base_quota
        remainders.append((raw_quota - base_quota, cluster.cluster_id))

    used = sum(quotas.values())
    remaining = family_budget - used
    for _fractional, cluster_id in sorted(
        remainders,
        key=lambda item: (-item[0], item[1]),
    )[:remaining]:
        quotas[cluster_id] += 1
    return quotas
