from __future__ import annotations

import sys

import pytest

from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.registry import get_registry
from hypergoal.core.registry._testing import clear_registry
from hypergoal.core.grammar.cfg import generate_cfg
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.types import Document, Seq, VectorCategorical


def _purge_transformers_modules() -> None:
    for name in list(sys.modules):
        if name == "hypergoal_transformers" or name.startswith(
            "hypergoal_transformers."
        ):
            sys.modules.pop(name, None)


@pytest.mark.finetune_smoke
def test_transformers_finetune_wrappers_appear_in_search_space_and_are_cfg_sampleable() -> (
    None
):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    clear_registry()
    _purge_transformers_modules()

    import hypergoal_transformers

    # Opt-in finetune registration.
    hypergoal_transformers.register_finetune_wrappers()

    finetune_algs: list[type] = []
    for entry in get_registry().values():
        tags = set(entry.tags)
        if "transformers" not in tags:
            continue
        if "finetune" not in tags:
            continue
        if "classifier" not in tags:
            continue
        finetune_algs.append(entry.cls)

    assert finetune_algs, "Expected at least one finetune classifier wrapper."
    registry = [entry.cls for entry in get_registry().values()]

    graph = build_prefix_graph(
        algorithms=finetune_algs,
        input_types=[Seq[Document]],
        output_type=VectorCategorical,
        include_target=True,
    )

    # Search space must be valid.
    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)

    # Sampling must be able to instantiate hyperparameterized finetune algorithms without
    # loading HF weights (we do not execute the pipeline).
    sampler = ModelSampler(
        ProbabilityModel(),
        random_state=19,
    )
    pipeline, _trace = sample_pipeline_from_prefix_graph(
        graph,
        sampler,
        registry=registry,
        max_iterations=100,
    )
    assert pipeline.steps

    for cls in finetune_algs[:3]:
        grammar = generate_cfg(cls, registry=registry)
        obj = grammar.sample(sampler=sampler, max_iterations=50)
        assert isinstance(obj, cls)
