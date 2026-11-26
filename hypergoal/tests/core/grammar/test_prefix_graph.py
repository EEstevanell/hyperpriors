import os
import random
import subprocess
import sys
import textwrap

import pytest


def test_prefix_graph_start_edges_and_end_edges_and_linear_bias() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import PrefixNode, build_prefix_graph
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Z(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class A(AlgorithmBase):
        def run(self, x: X) -> Z:
            raise NotImplementedError

    class B(AlgorithmBase):
        def run(self, z: Z) -> Y:
            raise NotImplementedError

    class C(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    start_succ = {
        n.last_algorithm
        for n in graph.successors(graph.start)
        if isinstance(n, PrefixNode)
    }
    assert start_succ == {A, C}

    # From a prefix ending in A (output Z), only B can follow due to linear bias.
    a_nodes = [n for n in graph.nodes() if getattr(n, "last_algorithm", None) is A]
    assert len(a_nodes) == 1
    a_node = a_nodes[0]
    a_succ = {
        n.last_algorithm for n in graph.successors(a_node) if isinstance(n, PrefixNode)
    }
    assert a_succ == {B}

    # End edges exist for nodes whose last output satisfies Y.
    end_preds = {
        n.last_algorithm
        for n in graph.predecessors(graph.end)
        if isinstance(n, PrefixNode)
    }
    assert end_preds == {B, C}


def test_prefix_graph_prunes_dead_end_prefixes() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Z(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class Dead(AlgorithmBase):
        def run(self, x: X) -> Z:
            raise NotImplementedError

    # No algorithm can produce Y from Z -> dead-end space.
    with pytest.raises(ValueError, match="No Start->End path"):
        build_prefix_graph(
            algorithms=[Dead],
            input_types=[X],
            output_type=Y,
            include_target=False,
        )


def test_uniform_sampler_is_deterministic_given_seed() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph, sample_uniform_pipeline
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class A(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    class B(AlgorithmBase):
        def run(self, x: X) -> Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    graph = build_prefix_graph(
        algorithms=[A, B],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    rng1 = random.Random(123)
    rng2 = random.Random(123)
    p1 = sample_uniform_pipeline(graph, rng=rng1)
    p2 = sample_uniform_pipeline(graph, rng=rng2)
    assert [type(s).__name__ for s in p1.steps] == [type(s).__name__ for s in p2.steps]


def test_uniform_sampler_fails_if_algorithm_not_default_constructible() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph, sample_uniform_pipeline
    from hypergoal.core.typesystem import SemanticType

    class X(SemanticType):
        pass

    class Y(SemanticType):
        pass

    class NeedsArg(AlgorithmBase):
        def __init__(self, x: int) -> None:
            self.x = x

        def run(self, x: X) -> Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[NeedsArg],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    with pytest.raises(TypeError, match="default-constructible"):
        sample_uniform_pipeline(graph, rng=random.Random(0))


def test_normalize_available_types_is_hash_seed_invariant() -> None:
    script = textwrap.dedent("""
        from hypergoal.core.grammar.prefix_graph import _normalize_available_types
        from hypergoal.core.typesystem import (
            ExpandedFeatureMatrix,
            MatrixContinuousDense,
            ReducedDimensionalityMatrix,
            SelectedFeatureMatrix,
        )

        normalized = _normalize_available_types(
            [
                MatrixContinuousDense,
                ReducedDimensionalityMatrix,
                SelectedFeatureMatrix,
                ExpandedFeatureMatrix,
            ]
        )
        values = sorted(
            f"{value.__module__}.{value.__qualname__}:{repr(value)}"
            for value in normalized
        )
        print("|".join(values))
        """)
    outputs: list[str] = []
    for seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        outputs.append(result.stdout.strip())

    assert len(set(outputs)) == 1
