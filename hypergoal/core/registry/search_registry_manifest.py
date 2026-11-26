"""Reachable search-registry manifest helpers.

This module derives the grammar-reachable algorithm closure for a resolved top-level
search space. The resulting manifest is used both for runtime metadata persistence and for
Hyperpriors prompt/surface construction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
from typing import Literal

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.grammar.cfg import OneOf, generate_cfg
from hypergoal.core.grammar.prefix_graph import PrefixGraph, PrefixNode
from hypergoal.core.registry.registry import AlgorithmEntry, get_registry

AlgorithmRole = Literal["top_level", "nested"]


@dataclass(frozen=True, slots=True)
class SearchRegistryManifestAlgorithm:
    """One algorithm reachable from the resolved search space."""

    cls: type[Algorithm]
    algorithm_id: str
    module: str
    qualname: str
    tags: tuple[str, ...]
    input_types: tuple[type[object], ...]
    output_type: type[object]
    roles: tuple[AlgorithmRole, ...]
    min_selector_depth: int


@dataclass(frozen=True, slots=True)
class SearchRegistrySelectorBinding:
    """One selector-to-algorithm reachability edge."""

    owner_algorithm_id: str
    owner_module: str
    owner_qualname: str
    selector_target: str
    selected_algorithm_id: str
    selected_module: str
    selected_qualname: str
    selector_depth: int


@dataclass(frozen=True, slots=True)
class SearchRegistryManifest:
    """Typed reachable search-registry closure."""

    top_level_algorithm_ids: tuple[str, ...]
    algorithms: tuple[SearchRegistryManifestAlgorithm, ...]
    selector_bindings: tuple[SearchRegistrySelectorBinding, ...]

    def algorithm_lookup(self) -> dict[str, SearchRegistryManifestAlgorithm]:
        return {algorithm.algorithm_id: algorithm for algorithm in self.algorithms}


@dataclass(slots=True)
class _MutableReachableAlgorithm:
    cls: type[Algorithm]
    tags: tuple[str, ...]
    roles: set[AlgorithmRole]
    min_selector_depth: int


def build_search_registry_manifest(
    *,
    top_level_algorithms: tuple[type[Algorithm], ...] | list[type[Algorithm]],
    registry: dict[str, AlgorithmEntry] | None = None,
) -> SearchRegistryManifest:
    """Build the reachable registry closure for one resolved search space."""

    registry_map = get_registry() if registry is None else dict(registry)
    registry_classes = tuple(
        sorted(
            {*(entry.cls for entry in registry_map.values()), *top_level_algorithms},
            key=_algorithm_sort_key,
        )
    )

    mutable_algorithms: dict[str, _MutableReachableAlgorithm] = {}
    selector_bindings: dict[
        tuple[str, str, str, int], SearchRegistrySelectorBinding
    ] = {}
    queue: deque[tuple[type[Algorithm], int]] = deque()
    best_depth_by_algorithm_id: dict[str, int] = {}

    for algorithm_cls in sorted(set(top_level_algorithms), key=_algorithm_sort_key):
        algorithm_id = algorithm_cls.__name__
        entry = registry_map.get(algorithm_id)
        mutable_algorithms[algorithm_id] = _MutableReachableAlgorithm(
            cls=algorithm_cls,
            tags=_sorted_tags(entry),
            roles={"top_level"},
            min_selector_depth=0,
        )
        best_depth_by_algorithm_id[algorithm_id] = 0
        queue.append((algorithm_cls, 0))

    while queue:
        owner_cls, owner_depth = queue.popleft()
        grammar = generate_cfg(owner_cls, registry=list(registry_classes))
        for production in grammar.productions_by_name().values():
            if not isinstance(production, OneOf):
                continue
            for option in production.options:
                child = grammar.namespace.get(option.name)
                if not inspect.isclass(child) or not issubclass(child, Algorithm):
                    continue
                child_cls = child
                child_id = child_cls.__name__
                child_depth = owner_depth + 1
                entry = registry_map.get(child_id)
                record = mutable_algorithms.get(child_id)
                if record is None:
                    record = _MutableReachableAlgorithm(
                        cls=child_cls,
                        tags=_sorted_tags(entry),
                        roles={"nested"},
                        min_selector_depth=child_depth,
                    )
                    mutable_algorithms[child_id] = record
                else:
                    record.roles.add("nested")
                    record.min_selector_depth = min(
                        record.min_selector_depth, child_depth
                    )
                selector_bindings[
                    (
                        owner_cls.__name__,
                        production.head.name,
                        child_id,
                        child_depth,
                    )
                ] = SearchRegistrySelectorBinding(
                    owner_algorithm_id=owner_cls.__name__,
                    owner_module=owner_cls.__module__,
                    owner_qualname=owner_cls.__qualname__,
                    selector_target=production.head.name,
                    selected_algorithm_id=child_id,
                    selected_module=child_cls.__module__,
                    selected_qualname=child_cls.__qualname__,
                    selector_depth=child_depth,
                )
                previous_depth = best_depth_by_algorithm_id.get(child_id)
                if previous_depth is None or child_depth < previous_depth:
                    best_depth_by_algorithm_id[child_id] = child_depth
                    queue.append((child_cls, child_depth))

    algorithms = tuple(
        SearchRegistryManifestAlgorithm(
            cls=record.cls,
            algorithm_id=record.cls.__name__,
            module=record.cls.__module__,
            qualname=record.cls.__qualname__,
            tags=record.tags,
            input_types=tuple(record.cls.input_types()),
            output_type=record.cls.output_type(),
            roles=tuple(sorted(record.roles)),
            min_selector_depth=int(record.min_selector_depth),
        )
        for _, record in sorted(mutable_algorithms.items(), key=lambda item: item[0])
    )
    return SearchRegistryManifest(
        top_level_algorithm_ids=tuple(
            sorted({algorithm.__name__ for algorithm in top_level_algorithms})
        ),
        algorithms=algorithms,
        selector_bindings=tuple(
            selector_bindings[key] for key in sorted(selector_bindings.keys())
        ),
    )


def build_search_registry_manifest_from_graph(
    graph: PrefixGraph,
    *,
    registry: dict[str, AlgorithmEntry] | None = None,
) -> SearchRegistryManifest:
    """Build the reachable registry closure for a prefix graph's top-level algorithms."""

    top_level_algorithms = tuple(
        sorted(
            {
                node.last_algorithm
                for node in graph.nodes()
                if isinstance(node, PrefixNode)
            },
            key=_algorithm_sort_key,
        )
    )
    return build_search_registry_manifest(
        top_level_algorithms=top_level_algorithms,
        registry=registry,
    )


def serialize_search_registry_manifest(
    manifest: SearchRegistryManifest,
) -> dict[str, object]:
    """Serialize a reachable registry manifest to deterministic JSON data."""

    return {
        "resolved_top_level_algorithms": list(manifest.top_level_algorithm_ids),
        "reachable_algorithms": [
            {
                "algorithm_id": algorithm.algorithm_id,
                "module": algorithm.module,
                "qualname": algorithm.qualname,
                "tags": list(algorithm.tags),
                "roles": list(algorithm.roles),
                "min_selector_depth": algorithm.min_selector_depth,
                "input_types": [
                    _type_ref(semantic_type) for semantic_type in algorithm.input_types
                ],
                "output_type": _type_ref(algorithm.output_type),
            }
            for algorithm in manifest.algorithms
        ],
        "selector_bindings": [
            {
                "owner_algorithm_id": binding.owner_algorithm_id,
                "owner_module": binding.owner_module,
                "owner_qualname": binding.owner_qualname,
                "selector_target": binding.selector_target,
                "selected_algorithm_id": binding.selected_algorithm_id,
                "selected_module": binding.selected_module,
                "selected_qualname": binding.selected_qualname,
                "selector_depth": binding.selector_depth,
            }
            for binding in manifest.selector_bindings
        ],
    }


def _algorithm_sort_key(algorithm_cls: type[Algorithm]) -> tuple[str, str, str]:
    return (
        algorithm_cls.__name__,
        algorithm_cls.__module__,
        algorithm_cls.__qualname__,
    )


def _sorted_tags(entry: AlgorithmEntry | None) -> tuple[str, ...]:
    if entry is None:
        return ()
    return tuple(sorted(entry.tags))


def _type_ref(value: type[object]) -> str:
    return f"{value.__module__}.{value.__qualname__}"
