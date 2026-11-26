"""Search bootstrap helpers for AutoML runtime orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from hypergoal.api._contrib_autoload import autoload_known_contrib_modules
from hypergoal.api.search_space import SearchSpace
from hypergoal.core.algorithms import Algorithm
from hypergoal.core.data import ArrowDataSource
from hypergoal.core.data.ref import ArrowDataSourceRef
from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.registry.search_registry_manifest import (
    build_search_registry_manifest,
    serialize_search_registry_manifest,
)
from hypergoal.core.typesystem.base import SemanticType
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search import SearchState

if TYPE_CHECKING:
    from hypergoal.optimization.hyperpriors.effective import HyperpriorEffectiveBuilder
    from hypergoal.optimization.search.state import GenerationTelemetryRecorder
    from hypergoal.optimization.hyperpriors.strategies import HyperpriorGenerator
    from hypergoal.optimization.hyperpriors.llm.config import (
        HyperpriorsLLMRuntimeConfig,
    )
    from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor


def _prefix_graph_compute_guards(
    algorithms: Sequence[type[Algorithm]],
) -> tuple[int, int]:
    algorithm_count = len(algorithms)
    max_nodes = max(10_000, algorithm_count * 16)
    max_edges = max(10_000, algorithm_count * algorithm_count)
    return max_nodes, max_edges


def resolve_search_space_or_raise(
    search_space: SearchSpace | None,
) -> tuple[list[type[Algorithm]], dict[str, object], dict[str, object]]:
    resolved_space = search_space if search_space is not None else SearchSpace()
    if search_space is None or search_space.algorithms is None:
        autoload_known_contrib_modules()

    algorithms, metadata = resolved_space.resolve()
    if not algorithms:
        raise ValueError(
            "Search space resolved to zero algorithms. Check SearchSpace filters and "
            "ensure required contrib modules are installed (autoload is best-effort; "
            "explicit imports are still supported)."
        )
    manifest = serialize_search_registry_manifest(
        build_search_registry_manifest(top_level_algorithms=tuple(algorithms))
    )
    return algorithms, metadata, manifest


def build_search_state(
    *,
    run_id: str,
    run_root: Path,
    algorithms: list[type[Algorithm]],
    input_types: Sequence[type[SemanticType]],
    output_type: type[SemanticType],
    data: ArrowDataSource,
    objectives: Sequence[MetricSpec],
    observables: Sequence[MetricSpec],
    population_size: int | None = None,
    hyperpriors_config: HyperpriorsConfig = HyperpriorsConfig(),
    hyperpriors_generator: HyperpriorGenerator | None = None,
    hyperpriors_effective_builder: HyperpriorEffectiveBuilder | None = None,
    hyperpriors_llm_runtime_config: HyperpriorsLLMRuntimeConfig | None = None,
    hyperpriors_llm_executor: StructuredOutputExecutor | None = None,
    generation_telemetry_recorder: GenerationTelemetryRecorder | None = None,
    evaluation_timeout_s: float | None = None,
    evaluation_memory_limit_bytes: int | None = None,
    max_generations: int | None = None,
    search_timeout_s: float | None = None,
) -> SearchState:
    resolved_hyperpriors_generator: HyperpriorGenerator | None
    resolved_hyperpriors_effective_builder: HyperpriorEffectiveBuilder | None
    if not hyperpriors_config.enabled:
        if hyperpriors_generator is not None:
            raise ValueError(
                "Invalid Hyperpriors wiring: hyperpriors_generator was provided but "
                "Hyperpriors is disabled (hyperpriors.enabled=false)."
            )
        if hyperpriors_effective_builder is not None:
            raise ValueError(
                "Invalid Hyperpriors wiring: hyperpriors_effective_builder was "
                "provided but Hyperpriors is disabled (hyperpriors.enabled=false)."
            )
        resolved_hyperpriors_generator = None
        resolved_hyperpriors_effective_builder = None
    else:
        if hyperpriors_generator is not None:
            if (
                hyperpriors_config.strategy != "single_chunk"
                or hyperpriors_config.backend != "noop"
            ):
                raise ValueError(
                    "Invalid Hyperpriors wiring: hyperpriors_generator injection requires "
                    "default Hyperpriors strategy knobs to avoid ambiguous behavior "
                    "(expected hyperpriors.strategy='single_chunk' and hyperpriors.backend='noop')."
                )
            resolved_hyperpriors_generator = hyperpriors_generator
        else:
            from hypergoal.optimization.hyperpriors.strategies import resolve_strategy

            if hyperpriors_config.backend == "llm" and (
                hyperpriors_llm_executor is None
                or hyperpriors_llm_runtime_config is None
            ):
                raise ValueError(
                    "Invalid Hyperpriors wiring: hyperpriors.backend='llm' requires "
                    "both hyperpriors_llm_runtime_config and hyperpriors_llm_executor "
                    "to be provided."
                )

            resolved_hyperpriors_generator = resolve_strategy(
                hyperpriors_config,
                llm_runtime_config=hyperpriors_llm_runtime_config,
                llm_executor=hyperpriors_llm_executor,
                evaluation_timeout_s=evaluation_timeout_s,
                evaluation_memory_limit_bytes=evaluation_memory_limit_bytes,
                max_generations=max_generations,
                search_timeout_s=search_timeout_s,
            )

        if hyperpriors_effective_builder is None:
            from hypergoal.optimization.hyperpriors.effective import (
                EffectivePolicyBuilder,
            )

            resolved_hyperpriors_effective_builder = EffectivePolicyBuilder()
        else:
            resolved_hyperpriors_effective_builder = hyperpriors_effective_builder

    data_path = run_root / "data"
    data.save(data_path)
    data_ref = ArrowDataSourceRef(
        path=data_path, schema=data.schema, num_rows=data.num_rows
    )

    max_nodes, max_edges = _prefix_graph_compute_guards(algorithms)
    graph = build_prefix_graph(
        algorithms=algorithms,
        input_types=tuple(input_types),
        output_type=output_type,
        include_target=True,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )

    maximize = tuple(bool(spec.maximize) for spec in objectives)
    base_model = ProbabilityModel()
    artifacts_root = run_root / "artifacts"

    return SearchState(
        run_id=run_id,
        graph=graph,
        data_ref=data_ref,
        objectives=tuple(objectives),
        observables=tuple(observables),
        maximize=maximize,
        base_model=base_model,
        hyperpriors_config=hyperpriors_config,
        hyperpriors_generator=resolved_hyperpriors_generator,
        artifacts_root=artifacts_root,
        population_size=population_size,
        hyperpriors_effective_builder=resolved_hyperpriors_effective_builder,
        generation_telemetry_recorder=generation_telemetry_recorder,
    )
