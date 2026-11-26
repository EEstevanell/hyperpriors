"""Typed runtime view-model rows for interactive search state."""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.observability.events import JsonValue


@dataclass(slots=True)
class PipelineActivityRow:
    evaluation_seq: int
    generation: int | None
    pipeline_hash: str | None
    source: str | None
    status: str
    primary_score: float | None
    short_repr: str | None
    repr_missing: bool
    repr_missing_reason: str
    sample_seq: int | None = None


@dataclass(slots=True)
class PipelineTerminalResult:
    evaluation_seq: int
    status: str
    objectives: dict[str, float]
    observations: dict[str, JsonValue]
    error_type: str | None = None
    error_message: str | None = None
    error_traceback: str | None = None
    warnings: tuple[str, ...] = ()
    crash_exit_code: int | None = None
    crash_signal: str | None = None
    custom: dict[str, JsonValue] | None = None


@dataclass(slots=True)
class ModelUpdateHistoryRow:
    generation: int
    evaluation_id: str | None
    evaluation_seq: int | None
    pipeline_hash: str | None
    source: str
    reward: float
    method: str
    target: str
    abs_delta: float | None
    signed_delta: float | None
    before: dict[str, JsonValue]
    after: dict[str, JsonValue]
    delta: dict[str, JsonValue]
    n_options: int | None = None
    option_index: int | None = None
    option_label: str | None = None
    option_catalog: tuple[str | None, ...] | None = None
    # (evaluation_id, pipeline_hash) of the elites behind a generation-level update.
    contributors: tuple[tuple[str, str], ...] = ()
    contributor_seqs: tuple[int, ...] = ()


@dataclass(slots=True)
class ModelExplorerView:
    mode: str
    title: str
    rows: list[dict[str, JsonValue]]
    jumpable_seqs: list[int | None]
    selected_index: int | None = None


@dataclass(slots=True)
class ModelDeltaRow:
    pipeline_hash: str
    generation: int
    score: float | None
    target: str | None = None
    signed_delta: float | None = None
    updates: int | None = None


@dataclass(slots=True)
class ModelSnapshotRow:
    generation: int
    captured_at: str
    categorical_count: int
    boolean_count: int
    numeric_count: int
    top_deltas: list[ModelDeltaRow]
    pipe_node_count: int = 0
    pipe_transition_count: int = 0
    numeric_clamp_count: int = 0
    updates_total: int | None = None
    abs_delta_total: float | None = None
    abs_delta_by_method: dict[str, float] | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "generation": int(self.generation),
            "captured_at": self.captured_at,
            "categorical_count": int(self.categorical_count),
            "boolean_count": int(self.boolean_count),
            "numeric_count": int(self.numeric_count),
            "pipe_node_count": int(self.pipe_node_count),
            "pipe_transition_count": int(self.pipe_transition_count),
            "numeric_clamp_count": int(self.numeric_clamp_count),
            "top_deltas": [
                {
                    "pipeline_hash": row.pipeline_hash,
                    "generation": int(row.generation),
                    "score": row.score,
                    "target": row.target,
                    "signed_delta": row.signed_delta,
                    "updates": row.updates,
                }
                for row in self.top_deltas
            ],
        }
        if self.updates_total is not None:
            payload["updates_total"] = int(self.updates_total)
        if self.abs_delta_total is not None:
            payload["abs_delta_total"] = float(self.abs_delta_total)
        if self.abs_delta_by_method is not None:
            payload["abs_delta_by_method"] = {
                str(key): float(value)
                for key, value in sorted(self.abs_delta_by_method.items())
            }
        return payload
