from __future__ import annotations

import json

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import DiscreteValue, build_prefix_graph, select_algorithm
from hypergoal.core.typesystem import SemanticType
from hypergoal.optimization.sampling import (
    ModelSampler,
    ReplaySampler,
    ProbabilityModel,
)
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.sampling.sampler import Sampler


class X(SemanticType):
    pass


class Z(SemanticType):
    pass


class Y(SemanticType):
    pass


class A(AlgorithmBase):
    def __init__(self) -> None:
        pass

    def run(self, x: X) -> Z:
        raise NotImplementedError


class B(AlgorithmBase):
    def __init__(self) -> None:
        pass

    def run(self, z: Z) -> Y:
        raise NotImplementedError


class C(AlgorithmBase):
    def __init__(self, *, k: DiscreteValue(1, 3) = 1) -> None:
        self.k = int(k)

    def run(self, x: X) -> Y:
        raise NotImplementedError


class AHost(AlgorithmBase):
    def __init__(self, inner: select_algorithm(X, Z, include=["binner"])) -> None:
        self.inner = inner

    def run(self, x: X) -> Y:
        raise NotImplementedError


class BInner(AlgorithmBase):
    def run(self, x: X) -> Z:
        raise NotImplementedError


class CBridge(AlgorithmBase):
    def run(self, z: Z) -> Y:
        raise NotImplementedError


def test_prefix_graph_sampling_returns_pipeline_and_json_trace() -> None:
    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    model = ProbabilityModel()
    # Start has two successors: A and C (see core tests). Bias toward C via W(C).
    model.update_pipe_node_weight("C", step=999.0)
    sampler = ModelSampler(model, random_state=0)

    pipeline, trace = sample_pipeline_from_prefix_graph(
        graph, sampler, max_iterations=20
    )
    assert [type(s).__name__ for s in pipeline.steps] == ["C"]
    json.dumps(trace)
    assert trace["0000.method"] == "weighted_choice"
    assert trace["0000.handle"] == "STRUCT.NEXT|__START__"
    assert trace["struct.0000.prev"] == "__START__"
    assert trace["struct.path"].endswith("__END__")
    # Candidate catalogs are deterministic and sorted (ascending; "__END__" last when present).
    cand0 = str(trace["struct.0000.candidates"]).split(",")
    assert cand0 == sorted(cand0)
    assert trace["0000.label"] == "C"
    # Hyperparameter sampling is traced as well (CFG leaf distributions).
    seen = False
    for i in range(100):
        prefix = f"{i:04d}"
        if f"{prefix}.method" not in trace:
            break
        if trace.get(f"{prefix}.handle") == "C_k":
            assert trace[f"{prefix}.method"] == "discrete"
            assert 1 <= int(trace[f"{prefix}.value"]) <= 3
            seen = True
            break
    assert seen


def test_prefix_graph_sampling_replays_identically() -> None:
    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    model = ProbabilityModel()
    replay = ReplaySampler(ModelSampler(model, random_state=123))

    p1, t1 = sample_pipeline_from_prefix_graph(graph, replay, max_iterations=20)
    replay.replay()
    p2, t2 = sample_pipeline_from_prefix_graph(graph, replay, max_iterations=20)
    assert [type(s).__name__ for s in p1.steps] == [type(s).__name__ for s in p2.steps]
    assert t1 == t2


def test_prefix_graph_sampling_uses_full_graph_registry_for_inner_algorithms() -> None:
    graph = build_prefix_graph(
        algorithms=[AHost, BInner, CBridge],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    model = ProbabilityModel()
    model.update_pipe_node_weight("AHost", step=999.0)
    sampler = ModelSampler(model, random_state=0)

    pipeline, _trace = sample_pipeline_from_prefix_graph(
        graph, sampler, max_iterations=20
    )
    assert [type(step).__name__ for step in pipeline.steps] == ["AHost"]
    assert isinstance(pipeline.steps[0].inner, BInner)


def test_prefix_graph_sampling_orders_end_last_when_present() -> None:
    class X1(SemanticType):
        pass

    class Y1(SemanticType):
        pass

    class Z1(SemanticType):
        pass

    class C1(AlgorithmBase):
        def run(self, x: X1) -> Y1:
            raise NotImplementedError

    class D1(AlgorithmBase):
        def run(self, y: Y1) -> Z1:
            raise NotImplementedError

    # Needed for `AlgorithmBase` type-hint resolution when using
    # `from __future__ import annotations` in this test module.
    C1.X1 = X1  # type: ignore[attr-defined]
    C1.Y1 = Y1  # type: ignore[attr-defined]
    D1.Y1 = Y1  # type: ignore[attr-defined]
    D1.Z1 = Z1  # type: ignore[attr-defined]

    graph = build_prefix_graph(
        algorithms=[C1, D1],
        input_types=[X1],
        output_type=Y1,
        include_target=False,
    )
    model = ProbabilityModel()
    model.update_pipe_node_weight("C1", step=999.0)  # force Start->C1
    sampler = ModelSampler(model, random_state=0)
    _pipeline, trace = sample_pipeline_from_prefix_graph(
        graph, sampler, max_iterations=20
    )

    # Second structure step is from C1 and includes "__END__" plus at least one successor.
    candidates = str(trace["struct.0001.candidates"]).split(",")
    assert candidates[-1] == "__END__"


def test_prefix_graph_sampling_fails_fast_on_invalid_structure_weights() -> None:
    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )
    model = ProbabilityModel()
    # Force an invalid state to verify "no silent fallbacks" for structure weights.
    model._pipe_node_weight["A"] = 0.0  # noqa: SLF001
    sampler = ModelSampler(model, random_state=0)
    try:
        _pipeline, _trace = sample_pipeline_from_prefix_graph(
            graph, sampler, max_iterations=20
        )
    except ValueError as exc:
        assert "Invalid pipe node weight" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected ValueError for invalid pipe node weight.")


def test_prefix_graph_sampling_requires_explicit_structure_model_for_plain_sampler() -> (
    None
):
    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    try:
        sample_pipeline_from_prefix_graph(
            graph,
            Sampler(random_state=0),
            max_iterations=20,
        )
    except TypeError as exc:
        msg = str(exc)
        assert "ProbabilityModel" in msg
        assert "ModelSampler" in msg
        assert "structure_model" in msg
    else:  # pragma: no cover
        raise AssertionError("Expected TypeError for missing structure_model.")


def test_prefix_graph_sampling_allows_plain_sampler_with_uniform_structure_model() -> (
    None
):
    graph = build_prefix_graph(
        algorithms=[A, B, C],
        input_types=[X],
        output_type=Y,
        include_target=False,
    )

    pipeline, trace = sample_pipeline_from_prefix_graph(
        graph,
        Sampler(random_state=0),
        structure_model=ProbabilityModel(),
        max_iterations=20,
    )
    assert pipeline.steps
    assert trace["0000.method"] == "weighted_choice"
    assert str(trace["0000.handle"]).startswith("STRUCT.NEXT|")
