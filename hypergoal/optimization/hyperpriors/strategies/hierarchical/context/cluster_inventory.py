"""Deterministic cluster inventory builder for hierarchical Hyperpriors."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.grammar import selector_gates
from hypergoal.core.grammar.prefix_graph import END, START, PrefixGraph, PrefixNode
from hypergoal.core.registry.search_registry_manifest import (
    SearchRegistryManifest,
    build_search_registry_manifest_from_graph,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalClusterInventoryError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.type_signatures import (
    semantic_type_slug,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
    NestedSelectorRef,
)


@dataclass(frozen=True, slots=True)
class _ClusterAccumulator:
    algorithm_ids: tuple[str, ...]
    normalized_input_types: tuple[str, ...]
    normalized_output_type: str
    reachable_from_root: bool
    can_reach_end: bool
    min_depth_from_root: int | None
    min_depth_to_end: int | None


def build_cluster_inventory_surface(
    *,
    graph: PrefixGraph,
    run_id: str,
    generation: int,
    max_focused_clusters: int,
) -> ClusterInventorySurface:
    """Build the deterministic cluster inventory for the active prefix graph."""

    active_algorithms = _active_generation_algorithms(graph)
    if not active_algorithms:
        raise HierarchicalClusterInventoryError(
            "Hierarchical strategy requires at least one active algorithm to build clusters.",
        )

    depth_from_root = _shortest_depths(graph=graph, start=graph.start, forward=True)
    depth_to_end = _shortest_depths(graph=graph, start=graph.end, forward=False)

    accumulators: dict[str, _ClusterAccumulator] = {}
    for node in sorted(
        (node for node in graph.nodes() if isinstance(node, PrefixNode)),
        key=_prefix_node_sort_key,
    ):
        algorithm = node.last_algorithm
        algorithm_name = algorithm.__name__
        input_slugs = tuple(semantic_type_slug(t) for t in algorithm.input_types())
        output_slug = semantic_type_slug(algorithm.output_type())
        cluster_id = _cluster_id_for_signature(
            input_slugs=input_slugs,
            output_slug=output_slug,
        )
        existing = accumulators.get(cluster_id)
        node_depth_from_root = depth_from_root.get(node)
        node_depth_to_end = depth_to_end.get(node)
        next_algorithm_ids = (
            tuple(sorted({*existing.algorithm_ids, algorithm_name}))
            if existing is not None
            else (algorithm_name,)
        )
        accumulators[cluster_id] = _ClusterAccumulator(
            algorithm_ids=next_algorithm_ids,
            normalized_input_types=input_slugs,
            normalized_output_type=output_slug,
            reachable_from_root=(existing.reachable_from_root if existing else False)
            or node_depth_from_root is not None,
            can_reach_end=(existing.can_reach_end if existing else False)
            or node_depth_to_end is not None,
            min_depth_from_root=_min_optional(
                existing.min_depth_from_root if existing else None,
                node_depth_from_root,
            ),
            min_depth_to_end=_min_optional(
                existing.min_depth_to_end if existing else None,
                node_depth_to_end,
            ),
        )

    search_registry_manifest = build_search_registry_manifest_from_graph(graph)
    for algorithm in search_registry_manifest.algorithms:
        input_slugs = tuple(semantic_type_slug(t) for t in algorithm.input_types)
        output_slug = semantic_type_slug(algorithm.output_type)
        cluster_id = _cluster_id_for_signature(
            input_slugs=input_slugs,
            output_slug=output_slug,
        )
        existing = accumulators.get(cluster_id)
        next_algorithm_ids = (
            tuple(sorted({*existing.algorithm_ids, algorithm.algorithm_id}))
            if existing is not None
            else (algorithm.algorithm_id,)
        )
        accumulators[cluster_id] = _ClusterAccumulator(
            algorithm_ids=next_algorithm_ids,
            normalized_input_types=input_slugs,
            normalized_output_type=output_slug,
            # A cluster first seen in the manifest has no prefix-graph node: its
            # algorithms are sampled only inside other algorithms.
            reachable_from_root=(
                False if existing is None else existing.reachable_from_root
            ),
            can_reach_end=False if existing is None else existing.can_reach_end,
            min_depth_from_root=(
                None if existing is None else existing.min_depth_from_root
            ),
            min_depth_to_end=None if existing is None else existing.min_depth_to_end,
        )

    clusters = tuple(
        ClusterDescriptor(
            cluster_id=cluster_id,
            normalized_input_types=acc.normalized_input_types,
            normalized_output_type=acc.normalized_output_type,
            algorithm_ids=acc.algorithm_ids,
            reachable_from_root=acc.reachable_from_root,
            can_reach_end=acc.can_reach_end,
            min_depth_from_root=acc.min_depth_from_root,
            min_depth_to_end=acc.min_depth_to_end,
            nested_selectors=(
                ()
                if acc.reachable_from_root
                else _cluster_nested_selectors(
                    cluster_id=cluster_id,
                    algorithm_ids=acc.algorithm_ids,
                    manifest=search_registry_manifest,
                )
            ),
        )
        for cluster_id, acc in sorted(accumulators.items())
    )
    return ClusterInventorySurface(
        run_id=run_id,
        generation=generation,
        clusters=clusters,
        max_focused_clusters=max_focused_clusters,
    )


def _active_generation_algorithms(graph: PrefixGraph) -> tuple[type[Algorithm], ...]:
    algorithms = {
        node.last_algorithm for node in graph.nodes() if isinstance(node, PrefixNode)
    }
    sorted_algorithms = tuple(
        sorted(
            algorithms,
            key=lambda cls: (cls.__name__, cls.__module__, cls.__qualname__),
        )
    )
    names = [algorithm.__name__ for algorithm in sorted_algorithms]
    duplicates = tuple(sorted({name for name in names if names.count(name) > 1}))
    if duplicates:
        raise HierarchicalClusterInventoryError(
            "Hierarchical strategy requires unique canonical algorithm names.",
            details={"duplicate_algorithm_names": list(duplicates)},
        )
    return sorted_algorithms


def _cluster_nested_selectors(
    *,
    cluster_id: str,
    algorithm_ids: tuple[str, ...],
    manifest: SearchRegistryManifest,
) -> tuple[NestedSelectorRef, ...]:
    """Return the host selectors through which a nested cluster's algorithms are sampled.

    The selector target is ``"{declaring class}_{parameter}"``, so the host is read from
    the target itself; this stays correct for components nested more than one level deep.
    """

    lookup = manifest.algorithm_lookup()
    members = set(algorithm_ids)
    refs: set[NestedSelectorRef] = set()
    for binding in manifest.selector_bindings:
        if binding.selected_algorithm_id not in members:
            continue
        host_id, separator, selector = binding.selector_target.partition("_")
        host = lookup.get(host_id)
        if not separator or not selector or host is None:
            raise HierarchicalClusterInventoryError(
                "Selector target does not name a host algorithm parameter.",
                details={
                    "cluster_id": cluster_id,
                    "selector_target": binding.selector_target,
                    "selected_algorithm_id": binding.selected_algorithm_id,
                },
            )
        refs.add(
            NestedSelectorRef(
                host_algorithm_id=host_id,
                selector=selector,
                gate=selector_gates(host.cls).get(selector),
            )
        )
    if not refs:
        raise HierarchicalClusterInventoryError(
            "Nested cluster records no host selector.",
            details={"cluster_id": cluster_id, "algorithm_ids": list(algorithm_ids)},
        )
    return tuple(sorted(refs, key=lambda ref: (ref.host_algorithm_id, ref.selector)))


def _shortest_depths(
    *,
    graph: PrefixGraph,
    start: object,
    forward: bool,
) -> Mapping[object, int]:
    depths: dict[object, int] = {start: 0}
    queue: deque[object] = deque([start])
    while queue:
        node = queue.popleft()
        current_depth = depths[node]
        neighbors = graph.successors(node) if forward else graph.predecessors(node)
        for neighbor in neighbors:
            if neighbor in depths:
                continue
            depths[neighbor] = current_depth + 1
            queue.append(neighbor)
    depths.pop(START if forward else END, None)
    return depths


def _cluster_id_for_signature(
    *,
    input_slugs: tuple[str, ...],
    output_slug: str,
) -> str:
    input_part = "_and_".join(input_slugs) if input_slugs else "no_input"
    return f"{input_part}_to_{output_slug}"


def _prefix_node_sort_key(node: PrefixNode) -> tuple[str, str, str]:
    algorithm = node.last_algorithm
    return (
        algorithm.__name__,
        algorithm.__module__,
        algorithm.__qualname__,
    )


def _min_optional(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return min(left, right)
