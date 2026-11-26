"""Run event contracts for search observability."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
EventType = Literal[
    "run_start",
    "generation_start",
    "pipeline_sampled",
    "evaluation_start",
    "evaluation_end",
    "generation_end",
    "run_end",
    "error",
]


@dataclass(frozen=True, slots=True)
class RunEvent:
    """Versioned event envelope for run-time operator logs."""

    event_type: EventType
    run_id: str
    timestamp: str
    schema_version: str = "v1"
    generation: int | None = None
    evaluation_id: str | None = None
    evaluation_seq: int | None = None
    sample_seq: int | None = None
    pipeline_hash: str | None = None
    status: str | None = None
    source: str | None = None
    metrics: dict[str, float] | None = None
    error_category: str | None = None
    error_message: str | None = None
    payload: dict[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if self.sample_seq is not None and int(self.sample_seq) <= 0:
            raise ValueError("sample_seq must be a positive integer when provided.")

    def to_dict(self) -> dict[str, JsonValue]:
        """Serialize to a compact JSON-friendly payload."""

        data: dict[str, JsonValue] = {
            "schema_version": self.schema_version,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
        }
        if self.generation is not None:
            data["generation"] = int(self.generation)
        if self.evaluation_id is not None:
            data["evaluation_id"] = self.evaluation_id
        if self.evaluation_seq is not None:
            data["evaluation_seq"] = int(self.evaluation_seq)
        if self.sample_seq is not None:
            data["sample_seq"] = int(self.sample_seq)
        if self.pipeline_hash is not None:
            data["pipeline_hash"] = self.pipeline_hash
        if self.status is not None:
            data["status"] = self.status
        if self.source is not None:
            data["source"] = self.source
        if self.metrics:
            data["metrics"] = {k: float(v) for k, v in self.metrics.items()}
        if self.error_category is not None:
            data["error_category"] = self.error_category
        if self.error_message is not None:
            data["error_message"] = self.error_message
        if self.payload:
            data["payload"] = self.payload
        return data


def utc_now_iso() -> str:
    """Return UTC ISO8601 timestamp for event payloads."""

    return datetime.now(UTC).isoformat()
