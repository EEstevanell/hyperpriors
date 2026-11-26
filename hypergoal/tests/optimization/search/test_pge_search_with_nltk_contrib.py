from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import uuid

import pytest

from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.grammar import PrefixGraph, build_prefix_graph
from hypergoal.core.grammar.prefix_graph import Node
from hypergoal.core.registry import filter_algorithms
from hypergoal.core.registry._testing import clear_registry
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.types import NormalizedTokenSeq, Sentence


def _load_nltk_algorithms() -> list[type]:
    pytest.importorskip("nltk")

    clear_registry()
    os.environ.setdefault("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "0")
    for name in list(sys.modules):
        if name == "hypergoal_nltk" or name.startswith("hypergoal_nltk."):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401

    algs = filter_algorithms(tags={"nltk"})
    assert algs
    return algs


def _has_start_to_end_path(graph: PrefixGraph) -> bool:
    seen: set[Node] = set()
    q: deque[Node] = deque([graph.start])
    while q:
        node = q.popleft()
        if node in seen:
            continue
        seen.add(node)
        if node == graph.end:
            return True
        q.extend(graph.successors(node))
    return False


def _safe_nltk_text_pipeline_algorithms() -> list[type]:
    all_algs = _load_nltk_algorithms()
    wanted = {
        "SpaceTokenizer",
        "ToktokTokenizer",
        "TreebankWordTokenizer",
        "TextLowerer",
    }
    selected = [alg for alg in all_algs if alg.__name__ in wanted]
    missing = sorted(wanted - {alg.__name__ for alg in selected})
    assert not missing, f"Missing expected NLTK pipeline algorithms: {missing}"
    return selected


def test_nltk_prefix_graph_has_valid_text_search_space() -> None:
    algs = _safe_nltk_text_pipeline_algorithms()

    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[Sentence],
        output_type=NormalizedTokenSeq,
        include_target=False,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)


def test_nltk_prefix_graph_sampling_runs_pipeline_on_sentence() -> None:
    algs = _safe_nltk_text_pipeline_algorithms()

    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[Sentence],
        output_type=NormalizedTokenSeq,
        include_target=False,
    )

    success = False
    for attempt in range(8):
        sampler = ModelSampler(
            ProbabilityModel(),
            random_state=101 + attempt,
        )
        pipeline, _trace = sample_pipeline_from_prefix_graph(
            graph,
            sampler,
            registry=algs,
            max_iterations=64,
        )

        try:
            values = pipeline.run(root_values={Sentence: "HyperGOAL Is Great"})
        except Exception:
            continue

        outputs = [t for t in values if issubclass(t, NormalizedTokenSeq)]
        if not outputs:
            continue

        output_values = values[outputs[-1]]
        assert len(output_values) > 0
        success = True
        break

    assert success, "Could not sample an executable NLTK text pipeline in 8 attempts."


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _DummyEvaluator(Evaluator):
    def evaluate(
        self,
        pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = data, objectives, observables, evaluation_seq
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(float(len(pipeline.steps)),),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def _artifacts_root(run_id: str) -> Path:
    return (
        Path("/tmp/hypergoal-tests/search/test_pge_search_with_nltk_contrib") / run_id
    )


def test_pge_search_runs_over_nltk_text_search_space() -> None:
    algs = _safe_nltk_text_pipeline_algorithms()
    graph = build_prefix_graph(
        algorithms=algs,
        input_types=[Sentence],
        output_type=NormalizedTokenSeq,
        include_target=False,
    )

    objectives = (MetricSpec(name="tok", module="x", maximize=True, signature={}),)
    state = SearchState(
        run_id="nltk-search-space",
        graph=graph,
        data_ref=_DummyRef(),
        objectives=objectives,
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=_artifacts_root("nltk-search-space"),
    )

    final_state = PGESearch(
        population_size=4,
        selection_ratio=0.5,
        random_state=17,
    ).run_state(state, _DummyEvaluator(), max_generations=1)

    assert final_state.archive
