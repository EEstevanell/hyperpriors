"""Model-update records and summaries for probabilistic-search observability."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import json
from typing import Literal, Mapping, Sequence

from hypergoal.optimization.evidence.types import JsonScalar, JsonValue
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.search.learning import EliteBatch, EliteSample

ModelUpdateCaptureLevel = Literal["off", "compact", "full"]
ModelUpdateSummaryLevel = Literal["off", "basic", "detailed"]

MODEL_UPDATES_SCHEMA_VERSION = "model_updates"
_MODE_VALUES: set[str] = {"off", "compact", "full"}
_SUMMARY_LEVEL_VALUES: set[str] = {"off", "basic", "detailed"}
_METHOD_VALUES: set[str] = {
    "pipe_node",
    "pipe_transition",
    "categorical",
    "choice",
    "boolean",
    "continuous",
    "discrete",
}


@dataclass(frozen=True, slots=True)
class ModelUpdateEvent:
    """One update target/value pair, used for observability records."""

    method: str
    target: str
    value: int | float | bool | None
    n_options: int | None = None
    option_label: str | None = None
    option_catalog: tuple[str | None, ...] | None = None


@dataclass(frozen=True, slots=True)
class ModelUpdateContributor:
    """One evaluated pipeline whose decisions fed a generation-level update."""

    evaluation_id: str
    evaluation_seq: int | None
    pipeline_hash: str

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "evaluation_id": self.evaluation_id,
            "evaluation_seq": (
                None if self.evaluation_seq is None else int(self.evaluation_seq)
            ),
            "pipeline_hash": self.pipeline_hash,
        }


@dataclass(frozen=True, slots=True)
class GenerationUpdateEvent:
    """One target updated by a generation-level learning step."""

    event: ModelUpdateEvent
    contributors: tuple[ModelUpdateContributor, ...]
    n_observations: int


@dataclass(frozen=True, slots=True)
class ModelUpdateRecord:
    """One applied learning update with before/after delta payloads.

    A record is identified either by one evaluation (``evaluation_id`` and
    ``pipeline_hash``) or, for generation-level updates, by the elites that produced it (``contributors``,
    with ``evaluation_id``/``evaluation_seq``/``pipeline_hash`` set to ``None``).
    """

    timestamp: str
    run_id: str
    generation: int
    evaluation_id: str | None
    evaluation_seq: int | None
    pipeline_hash: str | None
    source: str
    reward: float
    method: str
    target: str
    value: int | float | bool | None
    n_options: int | None
    mode: ModelUpdateCaptureLevel
    before: dict[str, JsonValue]
    after: dict[str, JsonValue]
    delta: dict[str, JsonValue]
    option_label: str | None = None
    option_catalog: tuple[str | None, ...] | None = None
    contributors: tuple[ModelUpdateContributor, ...] = ()
    n_observations: int | None = None
    schema_version: str = MODEL_UPDATES_SCHEMA_VERSION

    def to_dict(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "generation": int(self.generation),
            "evaluation_id": self.evaluation_id,
            "evaluation_seq": (
                None if self.evaluation_seq is None else int(self.evaluation_seq)
            ),
            "pipeline_hash": self.pipeline_hash,
            "source": self.source,
            "reward": float(self.reward),
            "method": self.method,
            "target": self.target,
            "value": self.value,
            "n_options": None if self.n_options is None else int(self.n_options),
            "option_label": self.option_label,
            "option_catalog": (
                None
                if self.option_catalog is None
                else [
                    {"option_idx": int(idx), "label": label}
                    for idx, label in enumerate(self.option_catalog)
                ]
            ),
            "mode": self.mode,
            "before": self.before,
            "after": self.after,
            "delta": self.delta,
            "contributors": [row.to_dict() for row in self.contributors],
            "n_observations": (
                None if self.n_observations is None else int(self.n_observations)
            ),
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, JsonValue]) -> "ModelUpdateRecord":
        payload = _ensure_mapping(data, "ModelUpdateRecord")
        _ensure_required_keys(
            payload,
            required={
                "schema_version",
                "timestamp",
                "run_id",
                "generation",
                "evaluation_id",
                "evaluation_seq",
                "pipeline_hash",
                "source",
                "reward",
                "method",
                "target",
                "value",
                "n_options",
                "mode",
                "before",
                "after",
                "delta",
            },
            name="ModelUpdateRecord",
        )
        schema_version = _ensure_str(payload.get("schema_version"), "schema_version")
        if schema_version != MODEL_UPDATES_SCHEMA_VERSION:
            raise ValueError(
                "schema_version must be "
                f"{MODEL_UPDATES_SCHEMA_VERSION!r} (got {schema_version!r})."
            )

        method = _ensure_str(payload.get("method"), "method")
        if method not in _METHOD_VALUES:
            raise ValueError(f"Unsupported method value: {method!r}.")

        mode_raw = _ensure_str(payload.get("mode"), "mode")
        mode = normalize_model_update_capture_level(mode_raw)

        value = payload.get("value")
        if value is not None and not isinstance(value, (bool, int, float)):
            raise ValueError("value must be int|float|bool|None.")

        n_options_raw = payload.get("n_options")
        n_options = _ensure_optional_int(n_options_raw, "n_options")
        option_label = _ensure_optional_str(payload.get("option_label"), "option_label")
        option_catalog = _ensure_optional_option_catalog(
            payload.get("option_catalog"), "option_catalog"
        )
        if method in {"categorical", "choice"} and (n_options is None or value is None):
            raise ValueError(
                "n_options must be provided for categorical/choice updates."
            )
        if method in {"pipe_node", "pipe_transition"} and n_options is not None:
            raise ValueError("n_options must be null for structure updates.")
        if option_label is not None and method not in {"categorical", "choice"}:
            raise ValueError(
                "option_label must be null for non-categorical/choice updates."
            )
        if option_catalog is not None and method not in {"categorical", "choice"}:
            raise ValueError(
                "option_catalog must be null for non-categorical/choice updates."
            )
        if (
            option_catalog is not None
            and n_options is not None
            and len(option_catalog) != int(n_options)
        ):
            raise ValueError(
                "option_catalog length must match n_options for categorical/choice "
                "updates."
            )

        evaluation_id = _ensure_optional_str(
            payload.get("evaluation_id"), "evaluation_id"
        )
        pipeline_hash = _ensure_optional_str(
            payload.get("pipeline_hash"), "pipeline_hash"
        )
        contributors = _ensure_contributors(payload.get("contributors"), "contributors")
        _ensure_update_identity(
            evaluation_id=evaluation_id,
            pipeline_hash=pipeline_hash,
            contributors=contributors,
        )
        return cls(
            schema_version=schema_version,
            timestamp=_ensure_str(payload.get("timestamp"), "timestamp"),
            run_id=_ensure_str(payload.get("run_id"), "run_id"),
            generation=_ensure_int(payload.get("generation"), "generation"),
            evaluation_id=evaluation_id,
            evaluation_seq=_ensure_optional_int(
                payload.get("evaluation_seq"), "evaluation_seq"
            ),
            pipeline_hash=pipeline_hash,
            source=_ensure_str(payload.get("source"), "source"),
            reward=_ensure_float(payload.get("reward"), "reward"),
            method=method,
            target=_ensure_str(payload.get("target"), "target"),
            value=value,
            n_options=n_options,
            mode=mode,
            before=_ensure_json_mapping(payload.get("before"), "before"),
            after=_ensure_json_mapping(payload.get("after"), "after"),
            delta=_ensure_json_mapping(payload.get("delta"), "delta"),
            option_label=option_label,
            option_catalog=option_catalog,
            contributors=contributors,
            n_observations=_ensure_optional_int(
                payload.get("n_observations"), "n_observations"
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelDriftSummary:
    """Per-generation aggregate drift summary."""

    timestamp: str
    run_id: str
    generation: int
    updates_total: int
    updates_by_method: dict[str, int]
    abs_delta_by_method: dict[str, float]
    top_target_deltas: list[dict[str, JsonScalar]]
    source_counts: dict[str, int]
    parameter_counts: dict[str, int] = field(default_factory=dict)
    schema_version: str = MODEL_UPDATES_SCHEMA_VERSION

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "generation": int(self.generation),
            "updates_total": int(self.updates_total),
            "updates_by_method": {
                str(k): int(v) for k, v in sorted(self.updates_by_method.items())
            },
            "abs_delta_by_method": {
                str(k): float(v) for k, v in sorted(self.abs_delta_by_method.items())
            },
            "top_target_deltas": [dict(row) for row in self.top_target_deltas],
            "source_counts": {
                str(k): int(v) for k, v in sorted(self.source_counts.items())
            },
            "parameter_counts": {
                str(k): int(v) for k, v in sorted(self.parameter_counts.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, JsonValue]) -> "ModelDriftSummary":
        payload = _ensure_mapping(data, "ModelDriftSummary")
        _ensure_required_keys(
            payload,
            required={
                "schema_version",
                "timestamp",
                "run_id",
                "generation",
                "updates_total",
                "updates_by_method",
                "abs_delta_by_method",
                "top_target_deltas",
                "source_counts",
            },
            name="ModelDriftSummary",
        )
        schema_version = _ensure_str(payload.get("schema_version"), "schema_version")
        if schema_version != MODEL_UPDATES_SCHEMA_VERSION:
            raise ValueError(
                "schema_version must be "
                f"{MODEL_UPDATES_SCHEMA_VERSION!r} (got {schema_version!r})."
            )
        return cls(
            schema_version=schema_version,
            timestamp=_ensure_str(payload.get("timestamp"), "timestamp"),
            run_id=_ensure_str(payload.get("run_id"), "run_id"),
            generation=_ensure_int(payload.get("generation"), "generation"),
            updates_total=_ensure_int(payload.get("updates_total"), "updates_total"),
            updates_by_method=_ensure_int_mapping(
                payload.get("updates_by_method"), "updates_by_method"
            ),
            abs_delta_by_method=_ensure_float_mapping(
                payload.get("abs_delta_by_method"), "abs_delta_by_method"
            ),
            top_target_deltas=_ensure_top_target_rows(
                payload.get("top_target_deltas"), "top_target_deltas"
            ),
            source_counts=_ensure_int_mapping(
                payload.get("source_counts"), "source_counts"
            ),
            parameter_counts=(
                _ensure_int_mapping(payload.get("parameter_counts"), "parameter_counts")
                if "parameter_counts" in payload
                else {}
            ),
        )


@dataclass(frozen=True, slots=True)
class _UpdateState:
    method: str
    weight: float | None = None
    transition_delta: float | None = None
    weights: tuple[float, ...] | None = None
    chosen_weight: float | None = None
    chosen_probability: float | None = None
    p_true: float | None = None
    mean: float | None = None
    dev: float | None = None


def normalize_model_update_capture_level(value: str) -> ModelUpdateCaptureLevel:
    """Normalize and validate model-update capture level."""

    candidate = value.strip().lower()
    if candidate not in _MODE_VALUES:
        raise ValueError(
            "model_update_capture_level must be one of: off, compact, full "
            f"(got {value!r})."
        )
    return candidate  # type: ignore[return-value]


def normalize_model_update_summary_level(value: str) -> ModelUpdateSummaryLevel:
    """Normalize and validate model-update summary level."""

    candidate = value.strip().lower()
    if candidate not in _SUMMARY_LEVEL_VALUES:
        raise ValueError(
            "model_update_summary_level must be one of: off, basic, detailed "
            f"(got {value!r})."
        )
    return candidate  # type: ignore[return-value]


def _parse_transition_target(target: str) -> tuple[str, str]:
    if "->" not in target:
        raise ValueError(
            "pipe_transition target must be formatted as 'PrevAlgName->NextAlgName'. "
            f"Got {target!r}."
        )
    prev, nxt = target.split("->", 1)
    prev_s = prev.strip()
    nxt_s = nxt.strip()
    if not prev_s or not nxt_s:
        raise ValueError(
            "pipe_transition target must be formatted as 'PrevAlgName->NextAlgName' "
            f"with non-empty sides. Got {target!r}."
        )
    return prev_s, nxt_s


def capture_update_state(
    model: ProbabilityModel, event: ModelUpdateEvent
) -> _UpdateState:
    """Capture model state for one update event without mutating the model.

    Raises:
        KeyError: if the target does not exist on ``model`` (learning ensures every
            target before capturing the ``before`` state).
    """

    method = event.method
    if not event.target:
        raise ValueError(f"{method} target must not be empty.")

    if method == "pipe_node":
        weight = model.get_pipe_node_weight(event.target)
        if weight is None:
            raise KeyError(f"pipe_node {event.target!r} does not exist on the model.")
        return _UpdateState(method=method, weight=float(weight))

    if method == "pipe_transition":
        prev, nxt = _parse_transition_target(event.target)
        delta = model.get_pipe_transition_delta(prev, nxt)
        if delta is None:
            raise KeyError(
                f"pipe_transition {event.target!r} does not exist on the model."
            )
        return _UpdateState(method=method, transition_delta=float(delta))

    if method in {"categorical", "choice"}:
        if event.n_options is None or int(event.n_options) <= 0:
            raise ValueError("n_options must be set (>= 1) for categorical decisions.")
        weights = model.get_categorical(event.target, n_options=int(event.n_options))
        if weights is None:
            raise KeyError(f"categorical {event.target!r} does not exist on the model.")
        if event.value is None:
            raise ValueError("categorical value must not be null.")
        chosen_index = int(event.value)
        if chosen_index < 0 or chosen_index >= len(weights):
            raise IndexError(
                "chosen categorical index out of bounds for target="
                f"{event.target!r}."
            )
        total = float(sum(weights))
        return _UpdateState(
            method=method,
            weights=tuple(float(w) for w in weights),
            chosen_weight=float(weights[chosen_index]),
            chosen_probability=float(weights[chosen_index]) / total,
        )

    if method == "boolean":
        p_true = model.get_boolean(event.target)
        if p_true is None:
            raise KeyError(f"boolean {event.target!r} does not exist on the model.")
        return _UpdateState(method=method, p_true=float(p_true))

    if method in {"continuous", "discrete"}:
        params = model.get_numeric(event.target)
        if params is None:
            raise KeyError(f"numeric {event.target!r} does not exist on the model.")
        return _UpdateState(
            method=method,
            mean=float(params.mean),
            dev=float(params.dev),
        )

    raise ValueError(f"Unsupported learning decision method: {method!r}.")


def update_state_payload(
    state: _UpdateState, *, mode: ModelUpdateCaptureLevel
) -> dict[str, JsonValue]:
    """Convert internal decision state into a JSON-friendly payload."""

    if state.method == "pipe_node":
        if state.weight is None:
            raise ValueError("pipe_node payload requires weight.")
        return {"weight": float(state.weight)}

    if state.method == "pipe_transition":
        if state.transition_delta is None:
            raise ValueError("pipe_transition payload requires delta.")
        return {"delta": float(state.transition_delta)}

    if state.method in {"categorical", "choice"}:
        if state.chosen_weight is None or state.chosen_probability is None:
            raise ValueError("categorical payload requires chosen_weight/probability.")
        payload: dict[str, JsonValue] = {
            "chosen_weight": float(state.chosen_weight),
            "chosen_probability": float(state.chosen_probability),
        }
        if mode == "full":
            if state.weights is None:
                raise ValueError("full categorical payload requires full weights.")
            payload["weights"] = [float(value) for value in state.weights]
        return payload

    if state.method == "boolean":
        if state.p_true is None:
            raise ValueError("boolean payload requires p_true.")
        return {"p_true": float(state.p_true)}

    if state.method in {"continuous", "discrete"}:
        if state.mean is None or state.dev is None:
            raise ValueError("numeric payload requires mean/dev.")
        return {"mean": float(state.mean), "dev": float(state.dev)}

    raise ValueError(f"Unsupported method in payload conversion: {state.method!r}.")


def update_delta_payload(
    before: _UpdateState,
    after: _UpdateState,
    *,
    mode: ModelUpdateCaptureLevel,
) -> dict[str, JsonValue]:
    """Build delta payload from before/after decision states."""

    if before.method != after.method:
        raise ValueError(
            "before/after methods mismatch: " f"{before.method!r} vs {after.method!r}."
        )

    method = before.method
    if method == "pipe_node":
        if before.weight is None or after.weight is None:
            raise ValueError("pipe_node delta requires weight state.")
        value = float(after.weight - before.weight)
        return {
            "weight": value,
            "signed_delta": value,
            "abs_delta": abs(value),
        }

    if method == "pipe_transition":
        if before.transition_delta is None or after.transition_delta is None:
            raise ValueError("pipe_transition delta requires delta state.")
        value = float(after.transition_delta - before.transition_delta)
        return {
            "delta": value,
            "signed_delta": value,
            "abs_delta": abs(value),
        }

    if method in {"categorical", "choice"}:
        if (
            before.weights is None
            or after.weights is None
            or before.chosen_weight is None
            or after.chosen_weight is None
            or before.chosen_probability is None
            or after.chosen_probability is None
        ):
            raise ValueError("categorical delta requires complete before/after state.")
        if len(before.weights) != len(after.weights):
            raise ValueError("categorical before/after weights must have equal length.")
        weights_delta = [
            float(a - b) for a, b in zip(after.weights, before.weights, strict=True)
        ]
        chosen_weight_delta = float(after.chosen_weight - before.chosen_weight)
        chosen_probability_delta = float(
            after.chosen_probability - before.chosen_probability
        )
        l1 = float(sum(abs(x) for x in weights_delta))
        # One record is written per observed option of a target, so drift totals use
        # the option's own probability change; ``l1`` keeps the whole-vector change.
        payload: dict[str, JsonValue] = {
            "chosen_weight": chosen_weight_delta,
            "chosen_probability": chosen_probability_delta,
            "l1": l1,
            "signed_delta": chosen_probability_delta,
            "abs_delta": abs(chosen_probability_delta),
        }
        if mode == "full":
            payload["weights"] = weights_delta
        return payload

    if method == "boolean":
        if before.p_true is None or after.p_true is None:
            raise ValueError("boolean delta requires p_true state.")
        value = float(after.p_true - before.p_true)
        return {
            "p_true": value,
            "signed_delta": value,
            "abs_delta": abs(value),
        }

    if method in {"continuous", "discrete"}:
        if (
            before.mean is None
            or after.mean is None
            or before.dev is None
            or after.dev is None
        ):
            raise ValueError("numeric delta requires mean/dev state.")
        mean_delta = float(after.mean - before.mean)
        dev_delta = float(after.dev - before.dev)
        return {
            "mean": mean_delta,
            "dev": dev_delta,
            "signed_delta": mean_delta,
            "abs_delta": abs(mean_delta) + abs(dev_delta),
        }

    raise ValueError(f"Unsupported method in delta conversion: {method!r}.")


def build_model_update_record(
    *,
    run_id: str,
    generation: int,
    source: str,
    reward: float,
    event: ModelUpdateEvent,
    mode: ModelUpdateCaptureLevel,
    before: _UpdateState,
    after: _UpdateState,
    evaluation_id: str | None = None,
    evaluation_seq: int | None = None,
    pipeline_hash: str | None = None,
    contributors: tuple[ModelUpdateContributor, ...] = (),
    n_observations: int | None = None,
    timestamp: str | None = None,
) -> ModelUpdateRecord:
    """Build a typed record for one applied model update.

    Pass either one evaluation (``evaluation_id`` + ``pipeline_hash``) or the
    ``contributors`` of a generation-level update.
    """

    if not run_id:
        raise ValueError("run_id must not be empty.")
    _ensure_update_identity(
        evaluation_id=evaluation_id,
        pipeline_hash=pipeline_hash,
        contributors=contributors,
    )
    if n_observations is not None and int(n_observations) <= 0:
        raise ValueError("n_observations must be >= 1 when provided.")
    if not source:
        raise ValueError("source must not be empty.")
    if not event.target:
        raise ValueError("event.target must not be empty.")

    ts = _utc_now_iso() if timestamp is None else timestamp
    return ModelUpdateRecord(
        timestamp=ts,
        run_id=run_id,
        generation=int(generation),
        evaluation_id=evaluation_id,
        evaluation_seq=evaluation_seq,
        pipeline_hash=pipeline_hash,
        source=source,
        reward=float(reward),
        method=event.method,
        target=event.target,
        value=event.value,
        n_options=event.n_options,
        mode=mode,
        before=update_state_payload(before, mode=mode),
        after=update_state_payload(after, mode=mode),
        delta=update_delta_payload(before, after, mode=mode),
        option_label=event.option_label,
        option_catalog=event.option_catalog,
        contributors=tuple(contributors),
        n_observations=None if n_observations is None else int(n_observations),
    )


def generation_update_events(
    batch: EliteBatch,
    elites: Sequence[EliteSample],
    *,
    option_labels: Mapping[tuple[str, int], str] | None = None,
) -> list[GenerationUpdateEvent]:
    """Describe every target a generation-level update touches, in a stable order.

    Structure, boolean and numeric targets yield one event each. Categorical targets
    yield one event per option the elites chose (``value`` = that option), so readers
    that interpret ``value`` as the chosen option keep working; all events of one target
    share the same before/after distribution.
    """

    labels = option_labels or {}

    def contributors_of(
        key: tuple[str, str, int | None],
    ) -> tuple[ModelUpdateContributor, ...]:
        indices = batch.contributors.get(key)
        if not indices:
            raise KeyError(f"No contributing elite recorded for update target {key!r}.")
        return tuple(
            ModelUpdateContributor(
                evaluation_id=elites[i].evaluation_id,
                evaluation_seq=elites[i].evaluation_seq,
                pipeline_hash=elites[i].pipeline_hash,
            )
            for i in indices
        )

    events: list[GenerationUpdateEvent] = []
    for name, count in sorted(batch.node_counts.items()):
        events.append(
            GenerationUpdateEvent(
                event=ModelUpdateEvent(method="pipe_node", target=name, value=None),
                contributors=contributors_of(("pipe_node", name, None)),
                n_observations=count,
            )
        )
    for (prev, nxt), count in sorted(batch.transition_counts.items()):
        target = f"{prev}->{nxt}"
        events.append(
            GenerationUpdateEvent(
                event=ModelUpdateEvent(
                    method="pipe_transition", target=target, value=None
                ),
                contributors=contributors_of(("pipe_transition", target, None)),
                n_observations=count,
            )
        )
    for handle, counts in sorted(batch.categorical.items()):
        for idx, count in enumerate(counts):
            if count == 0:
                continue
            events.append(
                GenerationUpdateEvent(
                    event=ModelUpdateEvent(
                        method="categorical",
                        target=handle,
                        value=idx,
                        n_options=len(counts),
                        option_label=labels.get((handle, idx)),
                    ),
                    contributors=contributors_of(("categorical", handle, idx)),
                    n_observations=count,
                )
            )
    for handle, values in sorted(batch.boolean.items()):
        events.append(
            GenerationUpdateEvent(
                event=ModelUpdateEvent(
                    method="boolean",
                    target=handle,
                    value=sum(values) / len(values),
                ),
                contributors=contributors_of(("boolean", handle, None)),
                n_observations=len(values),
            )
        )
    for handle, pool in sorted(batch.numeric.items()):
        method = "discrete" if pool.discrete else "continuous"
        events.append(
            GenerationUpdateEvent(
                event=ModelUpdateEvent(
                    method=method,
                    target=handle,
                    value=sum(pool.values) / len(pool.values),
                ),
                contributors=contributors_of((method, handle, None)),
                n_observations=len(pool.values),
            )
        )
    return events


def summarize_generation_updates(
    *,
    run_id: str,
    generation: int,
    updates: list[ModelUpdateRecord],
    top_targets: int,
    parameter_counts: Mapping[str, int] | None = None,
    timestamp: str | None = None,
) -> ModelDriftSummary:
    """Aggregate one generation of model-update records into a compact summary."""

    if top_targets <= 0:
        raise ValueError("top_targets must be >= 1.")

    updates_by_method: dict[str, int] = {}
    abs_delta_by_method: dict[str, float] = {}
    source_counts: dict[str, int] = {}
    target_abs: dict[str, float] = {}
    target_signed: dict[str, float] = {}
    target_updates: dict[str, int] = {}

    for update in updates:
        method = str(update.method)
        updates_by_method[method] = updates_by_method.get(method, 0) + 1

        abs_delta = _coerce_float(
            update.delta.get("abs_delta"), field="delta.abs_delta"
        )
        signed_delta = _coerce_float(
            update.delta.get("signed_delta"), field="delta.signed_delta"
        )
        abs_delta_by_method[method] = abs_delta_by_method.get(method, 0.0) + abs_delta

        source = str(update.source)
        source_counts[source] = source_counts.get(source, 0) + 1

        key = str(update.target)
        target_abs[key] = target_abs.get(key, 0.0) + abs_delta
        target_signed[key] = target_signed.get(key, 0.0) + signed_delta
        target_updates[key] = target_updates.get(key, 0) + 1

    ranked = sorted(
        target_abs.keys(),
        key=lambda key: (-float(target_abs[key]), key),
    )
    top_rows: list[dict[str, JsonScalar]] = []
    for key in ranked[:top_targets]:
        top_rows.append(
            {
                "target": key,
                "abs_delta": float(target_abs[key]),
                "signed_delta": float(target_signed.get(key, 0.0)),
                "updates": int(target_updates.get(key, 0)),
            }
        )

    counts: dict[str, int] = {}
    if parameter_counts is not None:
        for key, value in parameter_counts.items():
            if not isinstance(key, str) or not key:
                raise ValueError("parameter_counts keys must be non-empty strings.")
            counts[key] = _ensure_int(value, f"parameter_counts.{key}")

    ts = _utc_now_iso() if timestamp is None else timestamp
    return ModelDriftSummary(
        timestamp=ts,
        run_id=run_id,
        generation=int(generation),
        updates_total=len(updates),
        updates_by_method=updates_by_method,
        abs_delta_by_method=abs_delta_by_method,
        top_target_deltas=top_rows,
        source_counts=source_counts,
        parameter_counts=counts,
    )


def load_model_update_records(path: Path) -> list[ModelUpdateRecord]:
    """Load model-update records from JSONL file."""

    if not path.exists():
        return []
    rows: list[ModelUpdateRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            rows.append(ModelUpdateRecord.from_dict(_ensure_mapping(payload, "record")))
    return rows


def load_model_drift_summaries(path: Path) -> list[ModelDriftSummary]:
    """Load model-drift summaries from JSONL file."""

    if not path.exists():
        return []
    rows: list[ModelDriftSummary] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            rows.append(
                ModelDriftSummary.from_dict(_ensure_mapping(payload, "summary"))
            )
    return rows


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _coerce_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be float-compatible (got {value!r}).")
    return float(value)


def _ensure_mapping(value: object, name: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _ensure_json_mapping(value: object, field: str) -> dict[str, JsonValue]:
    mapping = _ensure_mapping(value, field)
    out: dict[str, JsonValue] = {}
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"{field} keys must be strings.")
        out[key] = _ensure_json_value(item, f"{field}.{key}")
    return out


def _ensure_json_value(value: object, field: str) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_ensure_json_value(item, field) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} mapping keys must be strings.")
            out[key] = _ensure_json_value(item, f"{field}.{key}")
        return out
    raise ValueError(f"{field} must be JSON-serializable (got {type(value)!r}).")


def _ensure_required_keys(
    payload: Mapping[str, JsonValue], required: set[str], name: str
) -> None:
    missing = [key for key in required if key not in payload]
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"{name} is missing required keys: {joined}.")


def _ensure_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _ensure_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int.")
    return int(value)


def _ensure_optional_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    return _ensure_int(value, field)


def _ensure_optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _ensure_str(value, field)


def _ensure_optional_option_catalog(
    value: object, field: str
) -> tuple[str | None, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list or null.")
    by_idx: dict[int, str | None] = {}
    max_idx = -1
    for index, item in enumerate(value):
        row = _ensure_mapping(item, f"{field}[{index}]")
        option_idx = _ensure_int(row.get("option_idx"), f"{field}[{index}].option_idx")
        if option_idx < 0:
            raise ValueError(f"{field}[{index}].option_idx must be >= 0.")
        label = _ensure_optional_str(row.get("label"), f"{field}[{index}].label")
        by_idx[option_idx] = label
        max_idx = max(max_idx, option_idx)
    if max_idx < 0:
        return tuple()
    return tuple(by_idx.get(idx) for idx in range(max_idx + 1))


def _ensure_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a float.")
    return float(value)


def _ensure_int_mapping(value: object, field: str) -> dict[str, int]:
    mapping = _ensure_mapping(value, field)
    out: dict[str, int] = {}
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"{field} keys must be strings.")
        out[key] = _ensure_int(item, f"{field}.{key}")
    return out


def _ensure_float_mapping(value: object, field: str) -> dict[str, float]:
    mapping = _ensure_mapping(value, field)
    out: dict[str, float] = {}
    for key, item in mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"{field} keys must be strings.")
        out[key] = _ensure_float(item, f"{field}.{key}")
    return out


def _ensure_top_target_rows(value: object, field: str) -> list[dict[str, JsonScalar]]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list.")
    rows: list[dict[str, JsonScalar]] = []
    for idx, item in enumerate(value):
        row = _ensure_mapping(item, f"{field}[{idx}]")
        out: dict[str, JsonScalar] = {}
        for key, payload in row.items():
            if not isinstance(key, str):
                raise ValueError(f"{field}[{idx}] keys must be strings.")
            if payload is not None and not isinstance(payload, (str, int, float, bool)):
                raise ValueError(
                    f"{field}[{idx}].{key} must be a JSON scalar (got {type(payload)!r})."
                )
            out[key] = payload
        rows.append(out)
    return rows


def _ensure_update_identity(
    *,
    evaluation_id: str | None,
    pipeline_hash: str | None,
    contributors: tuple[ModelUpdateContributor, ...],
) -> None:
    if contributors:
        if evaluation_id is not None or pipeline_hash is not None:
            raise ValueError(
                "Generation-level updates identify their elites via contributors; "
                "evaluation_id/pipeline_hash must be null."
            )
        return
    if not evaluation_id:
        raise ValueError(
            "evaluation_id must not be empty when contributors are absent."
        )
    if not pipeline_hash:
        raise ValueError(
            "pipeline_hash must not be empty when contributors are absent."
        )


def _ensure_contributors(
    value: object, field: str
) -> tuple[ModelUpdateContributor, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list or null.")
    rows: list[ModelUpdateContributor] = []
    for index, item in enumerate(value):
        row = _ensure_mapping(item, f"{field}[{index}]")
        rows.append(
            ModelUpdateContributor(
                evaluation_id=_ensure_str(
                    row.get("evaluation_id"), f"{field}[{index}].evaluation_id"
                ),
                evaluation_seq=_ensure_optional_int(
                    row.get("evaluation_seq"), f"{field}[{index}].evaluation_seq"
                ),
                pipeline_hash=_ensure_str(
                    row.get("pipeline_hash"), f"{field}[{index}].pipeline_hash"
                ),
            )
        )
    return tuple(rows)
