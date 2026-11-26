from __future__ import annotations

import os
import sys

import pytest

from hypergoal.api import SearchSpace
from hypergoal.core.grammar import PrefixGraph, PrefixNode, build_prefix_graph
from hypergoal.core.registry import AlgorithmEntry, get_registry
from hypergoal.core.registry._testing import clear_registry
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.search.result import pipeline_snapshot
from hypergoal.types import Document, Seq, VectorCategorical


def _load_movie_reviews_example_algorithms() -> list[type]:
    pytest.importorskip("sklearn")
    pytest.importorskip("nltk")

    clear_registry()
    os.environ.setdefault("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "0")
    for module_name in list(sys.modules):
        if module_name == "hypergoal_sklearn" or module_name.startswith(
            "hypergoal_sklearn."
        ):
            sys.modules.pop(module_name, None)
        if module_name == "hypergoal_nltk" or module_name.startswith("hypergoal_nltk."):
            sys.modules.pop(module_name, None)

    import hypergoal_nltk  # noqa: F401
    import hypergoal_sklearn  # noqa: F401

    search_space = SearchSpace(include_tags=["sklearn", "nltk"])
    algorithms, metadata = search_space.resolve(registry=get_registry())
    assert algorithms, (
        "Movie-reviews search space resolved to zero algorithms. "
        f"metadata={metadata!r}"
    )
    return algorithms


def _has_start_to_end_path(graph: PrefixGraph) -> bool:
    seen: set[object] = set()
    queue: list[object] = [graph.start]
    while queue:
        node = queue.pop(0)
        if node in seen:
            continue
        seen.add(node)
        if node == graph.end:
            return True
        queue.extend(graph.successors(node))
    return False


def test_movie_reviews_search_space_sampling_ends_with_classifiers() -> None:
    algorithms = _load_movie_reviews_example_algorithms()
    registry: dict[str, AlgorithmEntry] = get_registry()
    tags_by_cls = {entry.cls: entry.tags for entry in registry.values()}

    graph = build_prefix_graph(
        algorithms=algorithms,
        input_types=[Seq[Document]],
        output_type=VectorCategorical,
        include_target=True,
        max_nodes=5_000,
        max_edges=30_000,
    )

    assert _has_start_to_end_path(graph)

    end_predecessors = [
        node for node in graph.predecessors(graph.end) if isinstance(node, PrefixNode)
    ]
    assert end_predecessors, "Expected at least one algorithm node before End."

    for node in end_predecessors:
        tags = tags_by_cls.get(node.last_algorithm, frozenset())
        assert "classifier" in tags, (
            "Classification search space should terminate with classifier-tagged "
            f"algorithms, got {node.last_algorithm.__name__} tags={sorted(tags)!r}."
        )

    sampled_reprs: set[str] = set()
    for random_state in range(8):
        sampler = ModelSampler(
            model=ProbabilityModel(),
            random_state=2_024 + random_state,
        )
        pipeline, _trace = sample_pipeline_from_prefix_graph(
            graph,
            sampler,
            registry=algorithms,
            max_iterations=128,
        )
        assert pipeline.steps, "Sampled pipeline should contain at least one step."
        final_algorithm = type(pipeline.steps[-1])
        final_tags = tags_by_cls.get(final_algorithm, frozenset())
        assert "classifier" in final_tags, (
            "Sampled movie-reviews pipeline did not end in a classifier. "
            f"final_step={final_algorithm.__name__}, tags={sorted(final_tags)!r}"
        )
        pipeline_repr, _, _ = pipeline_snapshot(pipeline)
        sampled_reprs.add(pipeline_repr)

    assert len(sampled_reprs) >= 2, (
        "Expected to sample a couple of distinct pipelines, got: "
        f"{sorted(sampled_reprs)!r}"
    )
