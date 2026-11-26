"""Core evidence types for optimization-layer persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, TypeAlias

from hypergoal.optimization.sampling.trace import SamplerTrace

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
PipelineJson: TypeAlias = dict[str, JsonValue]

ExecutionStatusStr: TypeAlias = Literal[
    "SUCCESS",
    "TIMEOUT",
    "OOM",
    "CRASH",
    "ERROR",
    "REJECTED",
]

Observations: TypeAlias = dict[str, JsonScalar]
TelemetryRef: TypeAlias = dict[str, JsonScalar]
TelemetrySummary: TypeAlias = dict[str, JsonScalar]
CustomFields: TypeAlias = dict[str, JsonScalar]


@dataclass(frozen=True, slots=True)
class PipelineEvidence:
    """Immutable record of a single pipeline evaluation."""

    run_id: str
    evaluation_id: str
    generation: int

    pipeline_repr: str
    pipeline_json: PipelineJson
    pipeline_hash: str

    source: str
    sampler_trace: SamplerTrace

    status: ExecutionStatusStr
    fitness: tuple[float, ...] | None
    evaluation_seq: int | None = None

    observations: Observations = field(default_factory=dict)

    error_type: str | None = None
    error_message: str | None = None
    error_traceback: str | None = None

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    telemetry_ref: TelemetryRef | None = None
    telemetry_summary: TelemetrySummary = field(default_factory=dict)

    custom: CustomFields = field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """Return True when status indicates success."""

        return self.status == "SUCCESS"

    @property
    def is_failure(self) -> bool:
        """Return True when status indicates failure."""

        return self.status != "SUCCESS"


@dataclass(frozen=True)
class Generation:
    """Immutable record of a completed generation."""

    number: int
    evidence: tuple[PipelineEvidence, ...]

    @property
    def successful(self) -> list[PipelineEvidence]:
        """Successful evaluations (positive evidence)."""

        return [e for e in self.evidence if e.is_success]

    @property
    def failed(self) -> list[PipelineEvidence]:
        """Failed evaluations (negative evidence)."""

        return [e for e in self.evidence if e.is_failure]

    def by_source(self, source: str) -> list[PipelineEvidence]:
        """Filter evidence by sampling source."""

        return [e for e in self.evidence if e.source == source]

    @property
    def best(self) -> PipelineEvidence | None:
        """Best successful evaluation by first objective."""

        scored: list[tuple[float, PipelineEvidence]] = []
        for evidence in self.successful:
            fitness = evidence.fitness
            if fitness is None or len(fitness) == 0:
                continue
            scored.append((fitness[0], evidence))
        if not scored:
            return None
        return max(scored, key=lambda item: item[0])[1]
