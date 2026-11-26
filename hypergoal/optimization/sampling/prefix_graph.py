"""Prefix-graph sampling using a `Sampler` (optimization layer).

Why this lives in `optimization/`:
- The probability model and samplers are in `hypergoal/optimization/sampling/`.
- `core/` must not depend on `optimization/`.

This sampler:
- it samples a Start->End walk on a `PrefixGraph`,
- it instantiates algorithms via legacy-style CFG sampling (`generate_cfg`) to cover
  hyperparameter optimization,
- it returns an evidence-friendly `SamplerTrace`.
"""

from __future__ import annotations

import math
from typing import Iterable

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.grammar.cfg import generate_cfg
from hypergoal.core.grammar.prefix_graph import (
    EndNode,
    Node,
    PrefixGraph,
    PrefixNode,
    StartNode,
)
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.registry import (
    PIPE_SENTINEL_END,
    PIPE_SENTINEL_START,
    get_algorithms,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.replay import ReplaySampler
from hypergoal.optimization.sampling.sampler import Sampler
from hypergoal.optimization.sampling.trace import SamplerTrace


def _structure_handle(prev_alg_name: str) -> str:
    return f"STRUCT.NEXT|{prev_alg_name}"


def _candidate_sort_key(name: str) -> tuple[int, str]:
    # Deterministic ordering rule:
    # - sort candidate identity strings ascending
    # - order "__END__" last
    return (1, "") if name == PIPE_SENTINEL_END else (0, name)


def _ensure_structure_model(
    sampler: Sampler | ReplaySampler,
    *,
    structure_model: ProbabilityModel | None,
) -> ProbabilityModel:
    """Extract a `ProbabilityModel` for prefix-graph structure scoring.

    Prefix-graph structure selection uses `W(node) * Δ(prev,node)` scoring.
    To avoid silent "uniform scoring" fallbacks (which can surprise callers who
    expected learned structure weights), callers must provide a structure model
    explicitly when the sampler is not model-backed.
    """

    underlying = sampler.sampler if isinstance(sampler, ReplaySampler) else sampler
    if isinstance(underlying, ModelSampler):
        if structure_model is not None:
            raise TypeError(
                "structure_model cannot be provided when sampler is a ModelSampler; "
                "pass the model via ModelSampler(model=...) instead."
            )
        return underlying.model
    model = getattr(underlying, "model", None)
    if isinstance(model, ProbabilityModel):
        if structure_model is not None and structure_model is not model:
            raise TypeError(
                "structure_model conflicts with sampler.model. "
                "Pass a ModelSampler(model=...) or provide structure_model only."
            )
        return model
    if structure_model is None:
        raise TypeError(
            "Prefix-graph sampling requires a ProbabilityModel for structure scoring. "
            "Pass a ModelSampler(model=...) (recommended) or provide "
            "structure_model=ProbabilityModel() explicitly to sample with uniform W/Δ."
        )
    return structure_model


def _structure_candidates(
    successors: Iterable[Node],
) -> tuple[tuple[str, Node], ...]:
    out: list[tuple[str, Node]] = []
    for node in successors:
        if isinstance(node, PrefixNode):
            out.append((node.last_algorithm.__name__, node))
        elif isinstance(node, EndNode):
            out.append((PIPE_SENTINEL_END, node))
        else:  # StartNode cannot be a successor in a well-formed prefix graph.
            raise AssertionError(f"Unexpected successor node type: {type(node)}")

    # Fail fast on duplicate algorithm identities within a catalog.
    names = [name for name, _ in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(
            "Prefix-graph successor catalog contains duplicate algorithm identities. "
            f"Duplicates: {dupes!r}."
        )

    return tuple(sorted(out, key=lambda pair: _candidate_sort_key(pair[0])))


def sample_pipeline_from_prefix_graph(
    graph: PrefixGraph,
    sampler: Sampler | ReplaySampler,
    *,
    max_iterations: int = 100,
    registry: list[type[Algorithm]] | None = None,
    structure_model: ProbabilityModel | None = None,
) -> tuple[Pipeline, SamplerTrace]:
    """Sample a pipeline from a prefix graph and return (pipeline, sampler_trace).

    Args:
        graph: The prefix graph search space (Start/End + prefix nodes).
        sampler: A sampler used to choose the next successor at each step.
            If not already a `ReplaySampler`, it will be wrapped to produce a trace.
        max_iterations: Compute guard to avoid infinite loops on cyclic graphs.
        registry: Optional class registry used to resolve string/Union annotations in CFG
            generation. If not provided, it is derived from the prefix graph nodes.
        structure_model: Optional explicit `ProbabilityModel` used only for prefix-graph
            *structure* scoring when `sampler` is not a `ModelSampler` (or does not expose a
            compatible `.model`). This avoids silently falling back to uniform W/Δ scoring.

    Returns:
        A `(Pipeline, SamplerTrace)` pair.
    """

    if max_iterations <= 0:
        raise ValueError("max_iterations must be >= 1.")

    trace_sampler = (
        sampler if isinstance(sampler, ReplaySampler) else ReplaySampler(sampler)
    )
    model = _ensure_structure_model(trace_sampler, structure_model=structure_model)

    current: Node = graph.start
    path_nodes: list[PrefixNode] = []
    struct_steps: list[dict[str, str]] = []
    struct_path: list[str] = []

    for _ in range(max_iterations):
        successors = graph.successors(current)
        if not successors:
            raise ValueError("No Start->End path exists (stuck during sampling).")

        prev_alg_name = (
            PIPE_SENTINEL_START
            if isinstance(current, StartNode)
            else (
                current.last_algorithm.__name__
                if isinstance(current, PrefixNode)
                else PIPE_SENTINEL_START
            )  # pragma: no cover - defensive
        )

        candidates = _structure_candidates(successors)
        names = [name for name, _ in candidates]
        nodes = [node for _, node in candidates]

        scores: list[float] = []
        debug_rows: list[tuple[str, float, float, float]] = []
        for name in names:
            w = model.ensure_pipe_node_weight(name)
            d = model.ensure_pipe_transition_delta(prev_alg_name, name)
            score = float(w) * float(d)
            scores.append(score)
            debug_rows.append((name, float(w), float(d), float(score)))

        if any((not math.isfinite(s)) or s <= 0.0 for s in scores):
            details = ", ".join(
                f"{name}:(W={w:.6g},Δ={d:.6g},score={score:.6g})"
                for name, w, d, score in debug_rows
            )
            raise ValueError(
                "Degenerate structure catalog: some successor scores are non-finite or <= 0. "
                f"prev={prev_alg_name!r}, candidates={names!r}, details={details}. "
                "Remediation: ensure all W(*) and Δ(*,*) are strictly positive."
            )

        total = float(sum(scores))
        if not math.isfinite(total) or total <= 0.0:
            details = ", ".join(
                f"{name}:(W={w:.6g},Δ={d:.6g},score={score:.6g})"
                for name, w, d, score in debug_rows
            )
            raise ValueError(
                "Degenerate structure catalog: sum(scores) is non-finite or <= 0. "
                f"prev={prev_alg_name!r}, candidates={names!r}, details={details}. "
                "Remediation: ensure all W(*) and Δ(*,*) are strictly positive."
            )

        probs = [float(s) / total for s in scores]
        nxt = trace_sampler.weighted_choice(
            nodes,
            weights=scores,
            handle=_structure_handle(prev_alg_name),
        )
        struct_steps.append(
            {
                "prev": str(prev_alg_name),
                "candidates": ",".join(str(n) for n in names),
                "probs": ",".join(f"{p:.12g}" for p in probs),
            }
        )

        if isinstance(nxt, PrefixNode):
            path_nodes.append(nxt)
            struct_path.append(nxt.last_algorithm.__name__)
            current = nxt
            continue
        if isinstance(nxt, EndNode):
            struct_path.append(PIPE_SENTINEL_END)
            break
        raise AssertionError(f"Unexpected node type: {type(nxt)}")
    else:
        raise ValueError(
            "Sampling exceeded max_iterations; graph likely contains a cycle "
            "or End is unreachable from Start."
        )

    steps: list[Algorithm] = []
    if registry is None:
        graph_registry = {
            node.last_algorithm
            for node in graph.nodes()
            if isinstance(node, PrefixNode)
        }
        # Inner-algorithm selector annotations may require compatible classes that do not
        # appear as standalone graph nodes for the current outer pipeline signature.
        # Include currently registered algorithms to keep selector resolution flexible.
        global_registry = {cls for cls in get_algorithms()}
        registry = sorted(
            graph_registry | global_registry,
            key=lambda cls: (
                cls.__module__,
                cls.__qualname__,
                cls.__name__,
            ),
        )
    for n in path_nodes:
        cls = n.last_algorithm
        grammar = generate_cfg(cls, registry=registry)
        obj = grammar.sample(sampler=trace_sampler, max_iterations=max_iterations)
        if not isinstance(obj, Algorithm):
            raise TypeError(
                "CFG sampling must return an Algorithm instance. "
                f"Got {type(obj)} for class {cls.__name__}."
            )
        steps.append(obj)

    trace = trace_sampler.to_trace()
    trace["struct.path"] = "|".join(struct_path)
    for i, row in enumerate(struct_steps):
        prefix = f"struct.{i:04d}"
        trace[f"{prefix}.prev"] = row["prev"]
        trace[f"{prefix}.candidates"] = row["candidates"]
        trace[f"{prefix}.probs"] = row["probs"]
    return Pipeline(steps), trace
