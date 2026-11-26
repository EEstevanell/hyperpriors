"""Linear pipeline prefix graph.

This module implements the search-space substrate.

A uniform sampler is included to validate the substrate end-to-end.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Iterable, Mapping, Sequence

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.typesystem import Target


@dataclass(frozen=True, slots=True)
class StartNode:
    def __repr__(self) -> str:
        return "Start"


@dataclass(frozen=True, slots=True)
class EndNode:
    def __repr__(self) -> str:
        return "End"


START = StartNode()
END = EndNode()


@dataclass(frozen=True, slots=True)
class PrefixNode:
    """A node representing a pipeline prefix (last step + available types)."""

    last_algorithm: type[Algorithm]
    available_types: frozenset[type]

    @property
    def last_output_type(self) -> type:
        return self.last_algorithm.output_type()


Node = StartNode | EndNode | PrefixNode


@dataclass(frozen=True, slots=True)
class PrefixGraph:
    """A small directed graph wrapper used for prefix-space sampling."""

    adjacency: Mapping[Node, tuple[Node, ...]]
    reverse_adjacency: Mapping[Node, tuple[Node, ...]]
    start: StartNode = START
    end: EndNode = END

    def successors(self, node: Node) -> tuple[Node, ...]:
        return self.adjacency.get(node, ())

    def predecessors(self, node: Node) -> tuple[Node, ...]:
        return self.reverse_adjacency.get(node, ())

    def nodes(self) -> set[Node]:
        return set(self.adjacency) | set(self.reverse_adjacency)


def _sorted_algorithms(algorithms: Iterable[type[Algorithm]]) -> list[type[Algorithm]]:
    return sorted(
        algorithms,
        key=lambda algorithm: (
            algorithm.__module__,
            algorithm.__qualname__,
            algorithm.__name__,
        ),
    )


def _type_sort_key(value: type) -> tuple[str, str, str]:
    return (
        value.__module__,
        value.__qualname__,
        repr(value),
    )


def _safe_issubclass(subclass: type, superclass: type) -> bool:
    try:
        return issubclass(subclass, superclass)
    except TypeError:
        return False


def _is_semantically_equivalent(left: type, right: type) -> bool:
    return _safe_issubclass(left, right) and _safe_issubclass(right, left)


def _is_strict_semantic_subclass(subclass: type, superclass: type) -> bool:
    return _safe_issubclass(subclass, superclass) and not _safe_issubclass(
        superclass, subclass
    )


def _contains_semantically_equivalent_type(
    values: frozenset[type], candidate: type
) -> bool:
    return any(_is_semantically_equivalent(existing, candidate) for existing in values)


def _normalize_available_types(types: Iterable[type]) -> frozenset[type]:
    """Drop redundant supertypes when a more specific subtype is already available."""

    ordered = sorted(set(types), key=_type_sort_key)
    normalized: list[type] = []

    for candidate in ordered:
        has_strict_subclass = any(
            other is not candidate and _is_strict_semantic_subclass(other, candidate)
            for other in ordered
        )
        if has_strict_subclass:
            continue

        has_lower_equivalent = any(
            other is not candidate
            and _is_semantically_equivalent(other, candidate)
            and _type_sort_key(other) < _type_sort_key(candidate)
            for other in ordered
        )
        if has_lower_equivalent:
            continue

        normalized.append(candidate)

    return frozenset(normalized)


def build_prefix_graph(
    *,
    algorithms: Sequence[type[Algorithm]],
    input_types: Sequence[type],
    output_type: type,
    include_target: bool = True,
    max_nodes: int = 10_000,
    max_edges: int = 20_000,
) -> PrefixGraph:
    """Build and prune the prefix graph for a linear pipeline search space."""

    algs = _sorted_algorithms(algorithms)
    roots: set[type] = set(input_types)
    if include_target:
        roots.add(Target[output_type])
    roots_frozen = _normalize_available_types(roots)

    if max_nodes <= 0:
        raise ValueError("max_nodes must be >= 1.")
    if max_edges <= 0:
        raise ValueError("max_edges must be >= 1.")

    adj: dict[Node, set[Node]] = {START: set()}
    radj: dict[Node, set[Node]] = {END: set()}
    edge_count = 0

    def add_edge(u: Node, v: Node) -> None:
        nonlocal edge_count
        u_succ = adj.setdefault(u, set())
        if v in u_succ:
            return
        u_succ.add(v)
        radj.setdefault(v, set()).add(u)
        edge_count += 1
        if edge_count > max_edges:
            raise RuntimeError(
                "Prefix graph construction exceeded max_edges="
                f"{max_edges}. This is a compute guard (not a pipeline-length cap). "
                "Consider filtering the algorithm registry, tightening the task signature, "
                "or increasing max_edges."
            )

    # Node interning (avoid duplicates).
    node_cache: dict[tuple[type[Algorithm], frozenset[type]], PrefixNode] = {}

    def get_node(a: type[Algorithm], avail: frozenset[type]) -> PrefixNode:
        key = (a, avail)
        n = node_cache.get(key)
        if n is None:
            n = PrefixNode(last_algorithm=a, available_types=avail)
            node_cache[key] = n
            # +2 accounts for Start/End sentinels.
            if len(node_cache) + 2 > max_nodes:
                raise RuntimeError(
                    "Prefix graph construction exceeded max_nodes="
                    f"{max_nodes}. This is a compute guard (not a pipeline-length cap). "
                    "Consider filtering the algorithm registry, tightening the task signature, "
                    "or increasing max_nodes."
                )
        return n

    def is_idempotent(a: type[Algorithm]) -> bool:
        return a.input_types() == (a.output_type(),)

    # Initialize Start -> first-step nodes.
    open_q: deque[PrefixNode] = deque()
    for a in algs:
        if not a.is_compatible_with(roots_frozen):
            continue
        out_t = a.output_type()
        if _contains_semantically_equivalent_type(
            roots_frozen, out_t
        ) and not is_idempotent(a):
            continue
        avail = _normalize_available_types(set(roots_frozen) | {a.output_type()})
        n = get_node(a, avail)
        add_edge(START, n)
        open_q.append(n)

    # BFS expansion.
    seen: set[PrefixNode] = set()
    while open_q:
        node = open_q.popleft()
        if node in seen:
            continue
        seen.add(node)

        # End rule.
        if issubclass(node.last_output_type, output_type):
            add_edge(node, END)

        for a_next in algs:
            # XAutoLM heuristic: no immediate repetition.
            if a_next is node.last_algorithm:
                continue
            # Cycle guard: prevent chaining idempotent transforms (X -> X -> X ...).
            if is_idempotent(node.last_algorithm) and is_idempotent(a_next):
                continue
            if not a_next.is_compatible_with(node.available_types):
                continue

            # Linear dependence bias: at least one input accepts the previous output type.
            t_last = node.last_output_type
            if not any(issubclass(t_last, needed) for needed in a_next.input_types()):
                continue

            # XAutoLM heuristic: novel output unless idempotent.
            out_t = a_next.output_type()
            if _contains_semantically_equivalent_type(
                node.available_types, out_t
            ) and not is_idempotent(a_next):
                continue

            next_avail = _normalize_available_types(set(node.available_types) | {out_t})
            nxt = get_node(a_next, next_avail)
            add_edge(node, nxt)
            open_q.append(nxt)

    pruned = _prune_to_start_end(adj, radj, start=START, end=END)
    if pruned is None:
        raise ValueError(
            "No Start->End path exists for the given types and algorithms."
        )

    pruned_adj, pruned_radj = pruned
    return PrefixGraph(
        adjacency=_freeze_adjacency(pruned_adj),
        reverse_adjacency=_freeze_adjacency(pruned_radj),
    )


def _node_sort_key(node: Node) -> tuple[int, str, tuple[str, ...]]:
    if isinstance(node, StartNode):
        return (0, "", ())
    if isinstance(node, EndNode):
        return (2, "", ())
    return (
        1,
        ".".join(
            (
                node.last_algorithm.__module__,
                node.last_algorithm.__qualname__,
                node.last_algorithm.__name__,
            )
        ),
        tuple(sorted(repr(t) for t in node.available_types)),
    )


def _freeze_adjacency(
    adj: Mapping[Node, Iterable[Node]],
) -> dict[Node, tuple[Node, ...]]:
    return {k: tuple(sorted(v, key=_node_sort_key)) for k, v in adj.items()}


def _bfs_reachable(adjacency: Mapping[Node, Iterable[Node]], start: Node) -> set[Node]:
    seen: set[Node] = set()
    q: deque[Node] = deque([start])
    while q:
        n = q.popleft()
        if n in seen:
            continue
        seen.add(n)
        q.extend(adjacency.get(n, ()))
    return seen


def _prune_to_start_end(
    adj: Mapping[Node, Iterable[Node]],
    radj: Mapping[Node, Iterable[Node]],
    *,
    start: Node,
    end: Node,
) -> tuple[dict[Node, list[Node]], dict[Node, list[Node]]] | None:
    """Keep only nodes on some Start->End path."""

    reachable_from_start = _bfs_reachable(adj, start)
    can_reach_end = _bfs_reachable(radj, end)
    keep = reachable_from_start & can_reach_end

    if end not in keep:
        return None

    new_adj: dict[Node, list[Node]] = {}
    new_radj: dict[Node, list[Node]] = {}

    def add_edge(u: Node, v: Node) -> None:
        new_adj.setdefault(u, []).append(v)
        new_radj.setdefault(v, []).append(u)

    for u, vs in adj.items():
        if u not in keep:
            continue
        for v in vs:
            if v not in keep:
                continue
            add_edge(u, v)

    # Ensure sentinels exist in both maps for convenience.
    new_adj.setdefault(start, [])
    new_adj.setdefault(end, [])
    new_radj.setdefault(start, [])
    new_radj.setdefault(end, [])

    return new_adj, new_radj


def sample_uniform_pipeline(
    graph: PrefixGraph, *, rng: Random, max_iterations: int = 100
) -> Pipeline:
    """Sample a Start->End path uniformly and build a Pipeline.

    Algorithms must be default-constructible; hyperparameters are not sampled.
    """

    if max_iterations <= 0:
        raise ValueError("max_iterations must be >= 1.")

    current: Node = graph.start
    path_nodes: list[PrefixNode] = []

    for _ in range(max_iterations):
        succ = graph.successors(current)
        if not succ:
            raise ValueError("No Start->End path exists (stuck during sampling).")

        nxt = rng.choice(succ)
        if isinstance(nxt, PrefixNode):
            path_nodes.append(nxt)
            current = nxt
            continue

        if isinstance(nxt, EndNode):
            break

        raise AssertionError(f"Unexpected node type: {type(nxt)}")

    else:
        raise ValueError(
            "Sampling exceeded max_iterations; graph likely contains a cycle "
            "or End is unreachable from Start."
        )

    steps: list[Algorithm] = []
    for n in path_nodes:
        cls = n.last_algorithm
        try:
            steps.append(cls())
        except TypeError as e:
            raise TypeError(
                f"Algorithm {cls.__name__} is not default-constructible; "
                "the uniform prefix-graph sampler requires a no-argument constructor."
            ) from e

    return Pipeline(steps)
