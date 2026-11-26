"""Typed surface builders for hierarchical Hyperpriors stages."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Final, Literal, TypeAlias

from hypergoal.core.grammar.cfg import Distribution
from hypergoal.core.grammar.prefix_graph import PrefixGraph
from hypergoal.core.registry.search_registry_manifest import SearchRegistryManifest
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    ActionTarget,
    BooleanTarget,
    CategoricalTarget,
)
from hypergoal.optimization.hyperpriors.actions.validate import (
    load_action_surface_index_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.common import (
    _normalize,
    _require_global_algorithm_target,
    _target_owner_algorithm,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.surface.action_surface_index import (
    Tier1Budgets,
    build_tier1_action_surface_index_payload,
    iter_graph_cfg_productions,
)
from hypergoal.optimization.sampling.model import ProbabilityModel

_FULL_SURFACE_MAX_TARGETS = 4096

NumericValueType: TypeAlias = Literal["int", "float"]
_VALUE_TYPE_BY_DISTRIBUTION: Final[dict[str, NumericValueType]] = {
    "discrete": "int",
    "continuous": "float",
}


def build_full_hierarchical_surface(
    *,
    graph: PrefixGraph,
    run_id: str,
    generation: int,
    search_registry_manifest: SearchRegistryManifest | None = None,
) -> ActionSurfaceIndex:
    """Build the untruncated source-of-truth action surface used by hierarchical runtime."""

    payload = build_tier1_action_surface_index_payload(
        graph=graph,
        run_id=run_id,
        generation=generation,
        strategy="hierarchical",
        budgets=Tier1Budgets(
            max_actions=32,
            max_constraints=0,
            max_resample_retries=0,
        ),
        max_targets=_FULL_SURFACE_MAX_TARGETS,
        search_registry_manifest=search_registry_manifest,
    )
    surface = load_action_surface_index_payload(payload)
    if len(surface.targets) >= _FULL_SURFACE_MAX_TARGETS:
        raise HierarchicalStageValidationError(
            "Hierarchical full action surface exceeded the pinned internal target cap.",
            details={"max_targets_cap": _FULL_SURFACE_MAX_TARGETS},
        )
    return surface


def build_numeric_value_types(*, graph: PrefixGraph) -> dict[str, NumericValueType]:
    """Map each numeric handle to the value type the sampler draws for it.

    Reads the same CFG productions as the action surface
    (`iter_graph_cfg_productions`), so its keys are the surface's numeric targets. The
    surface itself carries no value type.
    """

    value_types: dict[str, NumericValueType] = {}
    for production in iter_graph_cfg_productions(graph):
        if not isinstance(production, Distribution):
            continue
        value_type = _VALUE_TYPE_BY_DISTRIBUTION.get(production.name)
        if value_type is None:
            continue
        handle = str(production.head.name)
        if value_types.setdefault(handle, value_type) != value_type:
            raise HierarchicalStageValidationError(
                "Conflicting numeric value types for one sampling handle.",
                details={
                    "target": handle,
                    "value_types": sorted({value_types[handle], value_type}),
                },
            )
    return value_types


def build_algorithm_assessment_surface(
    *,
    cluster: ClusterDescriptor,
    full_surface: ActionSurfaceIndex,
) -> dict[str, object]:
    """Build the cluster-local Stage-2 prompt surface."""

    catalog_labels = {
        option.label
        for option in _require_global_algorithm_target(full_surface).option_catalog
        if option.label is not None
    }
    algorithm_ids = sorted(cluster.algorithm_ids)
    for algorithm_id in algorithm_ids:
        if algorithm_id not in catalog_labels:
            raise HierarchicalStageValidationError(
                "Hierarchical algorithm assessment cluster contains an algorithm "
                "missing from the global algorithm catalog.",
                details={
                    "cluster_id": cluster.cluster_id,
                    "algorithm_id": algorithm_id,
                },
            )
    return {
        "cluster_id": cluster.cluster_id,
        "local_input_signature": (
            " + ".join(cluster.normalized_input_types)
            if cluster.normalized_input_types
            else "cluster-local input"
        ),
        "algorithms": [
            {"algorithm_id": algorithm_id} for algorithm_id in algorithm_ids
        ],
    }


def build_parameter_refinement_surface(
    *,
    full_surface: ActionSurfaceIndex,
    eligible_algorithm_ids: tuple[str, ...],
) -> ActionSurfaceIndex:
    """Build the Stage-3 validation surface for eligible cluster-local algorithms."""

    allowed_algorithms = set(eligible_algorithm_ids)
    targets = tuple(
        target
        for target in full_surface.targets
        if _target_owner_algorithm(target) in allowed_algorithms
    )
    return ActionSurfaceIndex(
        schema_version=full_surface.schema_version,
        run_id=full_surface.run_id,
        generation=full_surface.generation,
        created_at_utc=full_surface.created_at_utc,
        strategy=full_surface.strategy,
        chunks=full_surface.chunks,
        targets=targets,
        budgets=ActionSurfaceBudgets(
            max_actions=full_surface.budgets.max_actions,
            strength_levels=full_surface.budgets.strength_levels,
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def build_final_action_surface(
    *,
    full_surface: ActionSurfaceIndex,
    algorithm_ids: tuple[str, ...],
    parameter_surface: ActionSurfaceIndex,
    max_actions: int,
) -> ActionSurfaceIndex:
    """Build the final validation surface containing algorithm-global and parameter targets."""

    global_target = _require_global_algorithm_target(full_surface)
    allowed_algorithm_ids = set(algorithm_ids)
    if len(allowed_algorithm_ids) == 0:
        filtered_global_target = global_target
    else:
        filtered_catalog = tuple(
            option
            for option in global_target.option_catalog
            if option.label in allowed_algorithm_ids
        )
        if len(filtered_catalog) == 0:
            raise HierarchicalStageValidationError(
                "Final hierarchical action surface resolved no algorithm-global options.",
                details={"algorithm_ids": sorted(allowed_algorithm_ids)},
            )
        filtered_global_target = replace(
            global_target,
            option_catalog=filtered_catalog,
            n_options=len(filtered_catalog),
        )
    targets: tuple[ActionTarget, ...] = (
        filtered_global_target,
        *parameter_surface.targets,
    )
    return ActionSurfaceIndex(
        schema_version=full_surface.schema_version,
        run_id=full_surface.run_id,
        generation=full_surface.generation,
        created_at_utc=full_surface.created_at_utc,
        strategy=full_surface.strategy,
        chunks=full_surface.chunks,
        targets=targets,
        budgets=ActionSurfaceBudgets(
            max_actions=max_actions,
            strength_levels=full_surface.budgets.strength_levels,
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def _rank_parameter_targets(
    *,
    surface: ActionSurfaceIndex,
    base_model: ProbabilityModel,
    parameter_evidence: dict[str, object],
) -> tuple[ActionTarget, ...]:
    counts = parameter_evidence.get("target_counts")
    target_counts = counts if isinstance(counts, dict) else {}
    return tuple(
        sorted(
            surface.targets,
            key=lambda target: (
                0 if int(target_counts.get(target.target, 0)) > 0 else 1,
                -_target_entropy(target=target, base_model=base_model),
                target.target,
            ),
        )
    )


def _target_entropy(*, target: ActionTarget, base_model: ProbabilityModel) -> float:
    if isinstance(target, CategoricalTarget):
        weights = base_model.get_categorical(target.target, n_options=target.n_options)
        probabilities = _normalize(weights or tuple(1.0 for _ in target.option_catalog))
        return -sum(p * math.log(p) for p in probabilities if p > 0.0)
    if isinstance(target, BooleanTarget):
        p_true = base_model.get_boolean(target.target)
        p = 0.5 if p_true is None else float(p_true)
        q = 1.0 - p
        return -sum(value * math.log(value) for value in (p, q) if value > 0.0)
    prior = base_model.get_numeric(target.target)
    return float(prior.dev) if prior is not None else 1.0
