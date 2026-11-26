"""SearchState and GenerationState.

The search layer separates:
- state across generations (`SearchState`); its fields are replaced, except
  `base_model`, which `PGESearch` updates in place once per generation
- mutable per-generation accumulation (`GenerationState`)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Callable

from hypergoal.core.grammar import PrefixGraph
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search.result import SearchResult

if TYPE_CHECKING:
    from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
    from hypergoal.optimization.hyperpriors.effective import HyperpriorEffectiveBuilder
    from hypergoal.optimization.hyperpriors.strategies import HyperpriorGenerator


GenerationTelemetryRecorder = Callable[[int, str, dict[str, JsonValue]], None]


@dataclass(frozen=True, slots=True)
class SearchState:
    """State across a whole search run.

    The dataclass is frozen, but ``base_model`` is a mutable ``ProbabilityModel``
    that ``PGESearch`` updates in place once per generation.
    """

    run_id: str
    graph: PrefixGraph
    data_ref: DataSourceRef

    objectives: tuple[MetricSpec, ...]
    observables: tuple[MetricSpec, ...]
    maximize: tuple[bool, ...]

    base_model: ProbabilityModel
    hyperpriors_config: HyperpriorsConfig
    hyperpriors_generator: HyperpriorGenerator | None
    artifacts_root: Path
    population_size: int | None = None
    hyperpriors_effective_builder: HyperpriorEffectiveBuilder | None = None

    archive: tuple[SearchResult, ...] = ()
    generations: tuple[Generation, ...] = ()

    window: int = 2
    generation_telemetry_recorder: GenerationTelemetryRecorder | None = None

    def with_generation(self, gen: Generation) -> "SearchState":
        return replace(self, generations=(*self.generations, gen))

    def with_archive(self, archive: tuple[SearchResult, ...]) -> "SearchState":
        return replace(self, archive=archive)

    def with_base_model(self, model: ProbabilityModel) -> "SearchState":
        return replace(self, base_model=model)

    def recent_generations(self, k: int | None = None) -> tuple[Generation, ...]:
        kk = self.window if k is None else k
        if kk <= 0:
            return ()
        return self.generations[-kk:] if self.generations else ()

    def record_generation_telemetry_extension(
        self,
        *,
        generation: int,
        name: str,
        payload: dict[str, JsonValue],
    ) -> None:
        recorder = self.generation_telemetry_recorder
        if recorder is None:
            raise RuntimeError(
                "SearchState.generation_telemetry_recorder is not configured; "
                "generation telemetry extension emission requires runtime wiring."
            )
        recorder(int(generation), name, payload)

    def positive(self, k: int | None = None) -> list[PipelineEvidence]:
        return [e for g in self.recent_generations(k) for e in g.successful]

    def negative(self, k: int | None = None) -> list[PipelineEvidence]:
        return [e for g in self.recent_generations(k) for e in g.failed]

    @property
    def current_generation_number(self) -> int:
        return len(self.generations)


@dataclass(slots=True)
class GenerationState:
    """Mutable state within a single generation."""

    number: int
    effective_model: ProbabilityModel | None = None
    pending_evidence: list[PipelineEvidence] = field(default_factory=list)

    def record(self, evidence: PipelineEvidence) -> None:
        self.pending_evidence.append(evidence)

    def finalize(self) -> Generation:
        return Generation(number=self.number, evidence=tuple(self.pending_evidence))
