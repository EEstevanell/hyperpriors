import random

import pytest


def test_prefix_graph_no_immediate_repetition() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixNode, build_prefix_graph
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class Idempotent(AlgorithmBase):
        def run(self, x: X) -> X:
            raise NotImplementedError

    class ToY(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[Idempotent, ToY],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    idem_nodes = [
        n
        for n in graph.nodes()
        if isinstance(n, PrefixNode) and n.last_algorithm is Idempotent
    ]
    assert len(idem_nodes) == 1
    idem_node = idem_nodes[0]

    succ_algs = {
        n.last_algorithm
        for n in graph.successors(idem_node)
        if isinstance(n, PrefixNode)
    }
    assert succ_algs == {ToY}


def test_prefix_graph_novel_output_unless_idempotent() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixNode, build_prefix_graph
    from hypergoal.core.typesystem import SemanticType, Target

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class NonIdempotentSameOutput(AlgorithmBase):
        def run(self, x: X, y: Target[Y]) -> X:
            raise NotImplementedError

    class IdempotentSameOutput(AlgorithmBase):
        def run(self, x: X) -> X:
            raise NotImplementedError

    class ToY(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[NonIdempotentSameOutput, IdempotentSameOutput, ToY],
        input_types=[X],
        output_type=Y,
        include_target=True,
    )

    start_succ = {
        n.last_algorithm
        for n in graph.successors(graph.start)
        if isinstance(n, PrefixNode)
    }
    assert NonIdempotentSameOutput not in start_succ
    assert IdempotentSameOutput in start_succ
    assert ToY in start_succ


def test_prefix_graph_disallows_idempotent_chaining() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixNode, build_prefix_graph
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class NormalizeA(AlgorithmBase):
        def run(self, x: X) -> X:
            raise NotImplementedError

    class NormalizeB(AlgorithmBase):
        def run(self, x: X) -> X:
            raise NotImplementedError

    class ToY(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[NormalizeA, NormalizeB, ToY],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    nodes_a = [
        n
        for n in graph.nodes()
        if isinstance(n, PrefixNode) and n.last_algorithm is NormalizeA
    ]
    assert len(nodes_a) == 1
    succ_from_a = {
        n.last_algorithm
        for n in graph.successors(nodes_a[0])
        if isinstance(n, PrefixNode)
    }
    assert NormalizeB not in succ_from_a
    assert ToY in succ_from_a


def test_prefix_graph_two_sided_pruning_removes_nodes_not_reaching_end() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixNode, build_prefix_graph
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class Z(SemanticType):
        pass

    class Good(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

    class Dead(AlgorithmBase):
        def run(self, x: X) -> Z:
            raise NotImplementedError

    class Cycle(AlgorithmBase):
        def run(self, z: Z) -> Z:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[Good, Dead, Cycle],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    start_succ = {
        n.last_algorithm
        for n in graph.successors(graph.start)
        if isinstance(n, PrefixNode)
    }
    assert start_succ == {Good}

    node_algs = {n.last_algorithm for n in graph.nodes() if isinstance(n, PrefixNode)}
    assert Dead not in node_algs
    assert Cycle not in node_algs


def test_uniform_sampler_max_iterations_guard() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixGraph, PrefixNode, sample_uniform_pipeline
    from hypergoal.core.grammar.prefix_graph import EndNode, StartNode
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class A(AlgorithmBase):
        def run(self, x: X) -> X:
            raise NotImplementedError

    start = StartNode()
    end = EndNode()
    node = PrefixNode(last_algorithm=A, available_types=frozenset({X}))
    graph = PrefixGraph(
        adjacency={
            start: (node,),
            node: (node,),
            end: (),
        },
        reverse_adjacency={
            node: (start, node),
            start: (),
            end: (),
        },
        start=start,
        end=end,
    )

    with pytest.raises(ValueError, match="max_iterations"):
        sample_uniform_pipeline(graph, rng=random.Random(0), max_iterations=5)
