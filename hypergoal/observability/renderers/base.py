"""Renderer interfaces for search operator output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from hypergoal.observability.events import JsonValue, RunEvent
from hypergoal.observability.search_runtime.state_models import (
    ModelSnapshotRow,
    ModelUpdateHistoryRow,
    ModelExplorerView,
    PipelineActivityRow,
    PipelineTerminalResult,
)


@dataclass(frozen=True, slots=True)
class CandidateSummary:
    """Compact candidate summary shown in operator output and persisted artifacts."""

    pipeline_hash: str
    evaluation_id: str
    generation: int
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "pipeline_hash": self.pipeline_hash,
            "evaluation_id": self.evaluation_id,
            "generation": int(self.generation),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
        }


@dataclass(slots=True)
class ObjectiveMoment:
    """Streaming moments for one objective."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def clone(self) -> "ObjectiveMoment":
        return ObjectiveMoment(count=self.count, mean=self.mean, m2=self.m2)

    def observe(self, value: float) -> None:
        self.count += 1
        delta = float(value) - self.mean
        self.mean += delta / self.count
        delta2 = float(value) - self.mean
        self.m2 += delta * delta2

    def std(self) -> float | None:
        if self.count <= 0:
            return None
        variance = self.m2 / self.count
        return variance**0.5


@dataclass(slots=True)
class RunViewState:
    """Mutable state consumed by search renderers."""

    run_id: str
    mode: str
    objective_names: tuple[str, ...] = ()
    maximize: tuple[bool, ...] = ()
    max_generations: int | None = None
    current_generation: int | None = None
    generation_population: int | None = None
    generation_started: int = 0
    generation_evaluated: int = 0
    total_evaluated: int = 0
    success_count: int = 0
    error_count: int = 0
    pareto_front_size: int = 0
    throughput_evals_per_s: float | None = None
    evaluation_latency_p50_ms: float | None = None
    evaluation_latency_p95_ms: float | None = None
    evaluation_latency_p99_ms: float | None = None
    best_score: float | None = None
    best_pipeline_hash: str | None = None
    best_generation: int | None = None
    top_candidates: list[CandidateSummary] = field(default_factory=list)
    pareto_candidates: list[CandidateSummary] = field(default_factory=list)
    objective_generation_moments: dict[str, ObjectiveMoment] = field(
        default_factory=dict
    )
    objective_cumulative_moments: dict[str, ObjectiveMoment] = field(
        default_factory=dict
    )
    objective_generation_mean: dict[str, float] = field(default_factory=dict)
    objective_cumulative_mean: dict[str, float] = field(default_factory=dict)
    objective_generation_std: dict[str, float] = field(default_factory=dict)
    objective_cumulative_std: dict[str, float] = field(default_factory=dict)
    error_buckets: dict[str, int] = field(default_factory=dict)
    latest_error: str | None = None
    started_timestamp: str | None = None
    elapsed_s: float | None = None
    eta_s: float | None = None
    stop_requested: bool = False
    runtime_seq: int = 0
    command_feedback: str = (
        "Commands: help | pipelines on|off | inspect <selector>|clear | "
        "model on|off|generation <current|<generation>> | graph on|off | "
        "explorer base|effective|list|show|targets|target|trace|diff|graph|select|open|detail|back "
        "| top on|off | errors on|off | stop"
    )
    show_pipelines: bool = True
    show_leaderboard: bool = True
    show_errors: bool = True
    show_model: bool = False
    show_graph: bool = False
    model_generation: int | None = None
    model_explorer_plane: str | None = None
    model_explorer_mode: str = "summary"
    model_explorer_title: str = "Model explorer: summary"
    model_explorer_rows: list[dict[str, JsonValue]] = field(default_factory=list)
    model_explorer_jumpable_seqs: list[int | None] = field(default_factory=list)
    model_explorer_selected_index: int | None = None
    model_explorer_detail_enabled: bool = False
    model_explorer_breadcrumbs: list[ModelExplorerView] = field(default_factory=list)
    graph_mode: str | None = None
    graph_rows: list[dict[str, JsonValue]] = field(default_factory=list)
    model_graph_generation: int | None = None
    model_graph_metric: str | None = None
    model_graph_paths: dict[str, str] = field(default_factory=dict)
    model_graph_summary: dict[str, JsonValue] = field(default_factory=dict)
    graph_space_nodes: list[dict[str, JsonValue]] = field(default_factory=list)
    graph_space_edges: list[dict[str, JsonValue]] = field(default_factory=list)
    inspect_selector: str | None = None
    inspect_focus_seq: int | None = None
    inspect_focus_hash: str | None = None
    evaluation_started_at_by_seq: dict[int, str] = field(default_factory=dict)
    evaluation_latency_samples_ms: list[float] = field(default_factory=list)
    sampled_repr_by_seq: dict[int, str] = field(default_factory=dict)
    sampled_source_by_seq: dict[int, str] = field(default_factory=dict)
    sampled_hash_by_seq: dict[int, str] = field(default_factory=dict)
    sampled_pipeline_json_by_seq: dict[int, dict[str, JsonValue]] = field(
        default_factory=dict
    )
    sampled_repr_by_hash: dict[str, str] = field(default_factory=dict)
    sampled_pipeline_json_by_hash: dict[str, dict[str, JsonValue]] = field(
        default_factory=dict
    )
    pipeline_activity: list[PipelineActivityRow] = field(default_factory=list)
    pipeline_activity_version: int = 0
    terminal_result_by_seq: dict[int, PipelineTerminalResult] = field(
        default_factory=dict
    )
    model_update_history: list[ModelUpdateHistoryRow] = field(default_factory=list)
    model_snapshots: list[ModelSnapshotRow] = field(default_factory=list)


class SearchRenderer(Protocol):
    """Protocol implemented by all operator renderers."""

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        """Render an incoming event using current state."""

    def on_state(self, state: RunViewState) -> None:
        """Render state changes that are not tied to lifecycle events."""

    def close(self, state: RunViewState) -> None:
        """Release resources and flush output."""


@dataclass(frozen=True, slots=True)
class NullRenderer:
    """No-op renderer used by off mode."""

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        _ = event, state

    def on_state(self, state: RunViewState) -> None:
        _ = state

    def close(self, state: RunViewState) -> None:
        _ = state
