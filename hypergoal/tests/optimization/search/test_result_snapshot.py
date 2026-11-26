from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import generate_cfg, select_algorithm
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.typesystem import SemanticType
from hypergoal.optimization.sampling.sampler import Sampler
from hypergoal.optimization.search.result import pipeline_snapshot


class _X(SemanticType):
    pass


class _Y(SemanticType):
    pass


class _Inner(AlgorithmBase):
    def run(self, x: _X) -> _Y:
        raise NotImplementedError


class _Outer(AlgorithmBase):
    def __init__(self, inner: select_algorithm(_X, _Y, include=["inner"])) -> None:
        self.inner = inner

    def run(self, x: _X) -> _Y:
        raise NotImplementedError


def test_pipeline_snapshot_supports_nested_algorithm_params() -> None:
    grammar = generate_cfg(_Outer, registry=[_Inner])
    sampled_outer = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)

    pipeline = Pipeline([sampled_outer])
    rep, digest, payload = pipeline_snapshot(pipeline)

    assert "Outer" in rep
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert isinstance(payload, dict)
    algorithms = payload.get("algorithms")
    assert isinstance(algorithms, list)
    assert algorithms
    params = algorithms[0]["params"]
    assert isinstance(params, dict)
    assert "inner" in params
