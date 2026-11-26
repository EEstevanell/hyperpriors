from collections import deque

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import PrefixGraph, PrefixNode, build_prefix_graph
from hypergoal.core.grammar.prefix_graph import Node
from hypergoal.core.typesystem import SemanticType


def _has_start_to_end_path(graph: PrefixGraph) -> bool:
    seen: set[Node] = set()
    q: deque[Node] = deque([graph.start])
    while q:
        n = q.popleft()
        if n in seen:
            continue
        seen.add(n)
        if n == graph.end:
            return True
        q.extend(graph.successors(n))
    return False


def _generated_chain_registry(
    *,
    chain_length: int,
    distractors: int,
) -> tuple[list[type[AlgorithmBase]], type[SemanticType], type[SemanticType]]:
    """Generate a registry with a guaranteed X -> ... -> Y chain plus dead-end distractors."""

    if chain_length < 2:
        raise ValueError("chain_length must be >= 2")
    if distractors < 0:
        raise ValueError("distractors must be >= 0")

    types: list[type[SemanticType]] = []
    for i in range(chain_length + 2):
        types.append(type(f"T{i}", (SemanticType,), {}))

    t_in = types[0]
    t_out = types[chain_length]

    algorithms: list[type[AlgorithmBase]] = []

    for i in range(chain_length):
        t_src = types[i]
        t_dst = types[i + 1]

        def run(self, x: t_src) -> t_dst:  # type: ignore[name-defined]
            raise NotImplementedError

        alg = type(f"ChainStep{i}", (AlgorithmBase,), {"run": run})
        algorithms.append(alg)

    # Create dead-end algorithms that produce unique types not connected to the chain.
    for j in range(distractors):
        t_src = types[0]
        t_dst = type(f"Junk{j}", (SemanticType,), {})

        def run(self, x: t_src) -> t_dst:  # type: ignore[name-defined]
            raise NotImplementedError

        alg = type(f"DeadEnd{j}", (AlgorithmBase,), {"run": run})
        algorithms.append(alg)

    return algorithms, t_in, t_out


@pytest.mark.parametrize(
    ("chain_length", "distractors"),
    [
        (8, 2),  # small
        (40, 10),  # medium
        (180, 20),  # large (still fast; validates scaling with many algorithms)
    ],
)
def test_prefix_graph_builds_for_generated_registries_of_different_sizes(
    chain_length: int,
    distractors: int,
) -> None:
    algorithms, t_in, t_out = _generated_chain_registry(
        chain_length=chain_length,
        distractors=distractors,
    )

    graph = build_prefix_graph(
        algorithms=algorithms,
        input_types=[t_in],
        output_type=t_out,
        include_target=False,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)

    # Ensure dead-end algorithms do not survive pruning.
    node_algs = {n.last_algorithm for n in graph.nodes() if isinstance(n, PrefixNode)}
    assert all(a.__name__.startswith("ChainStep") for a in node_algs)


def test_prefix_graph_compute_guards_raise_runtimeerror() -> None:
    algorithms, t_in, t_out = _generated_chain_registry(chain_length=30, distractors=0)

    # With depthless nodes, a pure chain creates ~chain_length nodes; set a low guard to trigger.
    with pytest.raises(RuntimeError, match="max_nodes"):
        build_prefix_graph(
            algorithms=algorithms,
            input_types=[t_in],
            output_type=t_out,
            include_target=False,
            max_nodes=10,
            max_edges=10_000,
        )


def test_generated_registry_invariants_are_sane() -> None:
    algorithms, t_in, t_out = _generated_chain_registry(chain_length=6, distractors=3)
    assert t_in is not t_out
    assert len(algorithms) == 6 + 3
    assert any(a.__name__ == "ChainStep0" for a in algorithms)
    assert any(a.__name__ == "DeadEnd0" for a in algorithms)


def test_generated_registry_has_at_least_one_valid_path_even_if_shuffled() -> None:
    # Ensure builder does not depend on input order.
    algorithms, t_in, t_out = _generated_chain_registry(chain_length=12, distractors=7)
    shuffled: list[type[AlgorithmBase]] = list(reversed(algorithms))

    graph = build_prefix_graph(
        algorithms=shuffled,
        input_types=[t_in],
        output_type=t_out,
        include_target=False,
    )
    assert _has_start_to_end_path(graph)
