from __future__ import annotations

from hypergoal.api.runtime.bootstrap import _prefix_graph_compute_guards
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.typesystem import SemanticType


class _InputType(SemanticType):
    pass


class _OutputType(SemanticType):
    pass


class _DummyAlgorithm(AlgorithmBase):
    def run(self, x: _InputType) -> _OutputType:
        raise NotImplementedError


def test_prefix_graph_compute_guards_have_minimum_budget() -> None:
    max_nodes, max_edges = _prefix_graph_compute_guards([_DummyAlgorithm])
    assert max_nodes == 10_000
    assert max_edges == 10_000


def test_prefix_graph_compute_guards_scale_with_registry_size() -> None:
    max_nodes, max_edges = _prefix_graph_compute_guards([_DummyAlgorithm] * 182)
    assert max_nodes == 10_000
    assert max_edges == 33_124
