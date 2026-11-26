from collections import deque

from hypergoal.core.grammar import PrefixGraph, PrefixNode, build_prefix_graph
from hypergoal.core.grammar.prefix_graph import Node
from hypergoal.types import (
    MatrixContinuousDense,
    Target,
    VectorCategorical,
    VectorContinuous,
)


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


def test_prefix_graph_integration_classification_like() -> None:
    from hypergoal.core.algorithms import AlgorithmBase

    class Standardizer(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
            raise NotImplementedError

    class LogisticRegressionLike(AlgorithmBase):
        def run(
            self, X: MatrixContinuousDense, y: Target[VectorCategorical]
        ) -> VectorCategorical:
            raise NotImplementedError

    class KMeansLike(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[Standardizer, LogisticRegressionLike, KMeansLike],
        input_types=[MatrixContinuousDense],
        output_type=VectorCategorical,
        include_target=True,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)

    algs_in_graph = {
        n.last_algorithm for n in graph.nodes() if isinstance(n, PrefixNode)
    }
    assert Standardizer in algs_in_graph
    assert LogisticRegressionLike in algs_in_graph
    assert KMeansLike in algs_in_graph


def test_prefix_graph_integration_regression_like_prunes_dead_branches() -> None:
    from hypergoal.core.algorithms import AlgorithmBase

    class Standardizer(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
            raise NotImplementedError

    class LinearRegressionLike(AlgorithmBase):
        def run(
            self, X: MatrixContinuousDense, y: Target[VectorContinuous]
        ) -> VectorContinuous:
            raise NotImplementedError

    class KMeansLike(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[Standardizer, LinearRegressionLike, KMeansLike],
        input_types=[MatrixContinuousDense],
        output_type=VectorContinuous,
        include_target=True,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)

    algs_in_graph = {
        n.last_algorithm for n in graph.nodes() if isinstance(n, PrefixNode)
    }
    assert Standardizer in algs_in_graph
    assert LinearRegressionLike in algs_in_graph
    assert KMeansLike not in algs_in_graph


def test_prefix_graph_integration_clustering_like() -> None:
    from hypergoal.core.algorithms import AlgorithmBase

    class Standardizer(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
            raise NotImplementedError

    class KMeansLike(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[Standardizer, KMeansLike],
        input_types=[MatrixContinuousDense],
        output_type=VectorCategorical,
        include_target=False,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)

    algs_in_graph = {
        n.last_algorithm for n in graph.nodes() if isinstance(n, PrefixNode)
    }
    assert Standardizer in algs_in_graph
    assert KMeansLike in algs_in_graph
