"""Raw probability-model artifact helpers for post-generation observability."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Mapping

from hypergoal.optimization.evidence.types import JsonValue
from hypergoal.optimization.search.model_updates import ModelUpdateRecord
from hypergoal.optimization.sampling.model import ProbabilityModel

MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE = "model_probabilities.raw"


def build_model_probabilities_raw_payload(
    *,
    run_id: str,
    generation: int,
    model: ProbabilityModel,
    updates: list[ModelUpdateRecord],
    timestamp: str | None = None,
) -> dict[str, JsonValue]:
    """Build one deterministic raw artifact payload for a generation."""

    if not run_id:
        raise ValueError("run_id must be a non-empty string.")
    if generation < 0:
        raise ValueError("generation must be >= 0.")

    timestamp_value = _resolve_timestamp(timestamp)

    payload: dict[str, JsonValue] = {
        "artifact_type": MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE,
        "timestamp": timestamp_value,
        "run_id": run_id,
        "generation": int(generation),
        "distribution_counts": {
            key: int(value)
            for key, value in sorted(model.distribution_counts().items())
        },
        "pipe_node_weight": {
            key: float(value) for key, value in sorted(model._pipe_node_weight.items())
        },
        "pipe_transition_delta": {
            f"{prev}->{nxt}": float(value)
            for (prev, nxt), value in sorted(model._pipe_transition_delta.items())
        },
        "categorical": {
            key: {"weights": [float(w) for w in params.weights]}
            for key, params in sorted(model._categorical.items())
        },
        "boolean": {
            key: {"p_true": float(params.p_true)}
            for key, params in sorted(model._boolean.items())
        },
        "numeric": {
            key: {"mean": float(params.mean), "dev": float(params.dev)}
            for key, params in sorted(model._numeric.items())
        },
        "numeric_clamp": {
            key: {"min": float(bounds[0]), "max": float(bounds[1])}
            for key, bounds in sorted(model._numeric_clamp.items())
        },
        "deltas": {
            "updates": [row.to_dict() for row in updates],
            "totals_by_target": _aggregate_deltas_by_target(updates),
            "totals_by_method": _aggregate_deltas_by_method(updates),
        },
    }
    validate_model_probabilities_raw_payload(payload)
    return payload


def validate_model_probabilities_raw_payload(payload: Mapping[str, JsonValue]) -> None:
    """Validate shape for one raw model-probabilities artifact payload."""

    required = {
        "artifact_type",
        "timestamp",
        "run_id",
        "generation",
        "distribution_counts",
        "pipe_node_weight",
        "pipe_transition_delta",
        "categorical",
        "boolean",
        "numeric",
        "numeric_clamp",
        "deltas",
    }
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise ValueError(f"Missing required payload keys: {', '.join(missing)}.")

    artifact_type = payload.get("artifact_type")
    if artifact_type != MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE:
        raise ValueError(
            "artifact_type must be "
            f"{MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE!r} (got {artifact_type!r})."
        )

    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")

    generation = payload.get("generation")
    if not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be an integer >= 0.")

    timestamp = payload.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp:
        raise ValueError("timestamp must be a non-empty string.")

    for key in (
        "distribution_counts",
        "pipe_node_weight",
        "pipe_transition_delta",
        "categorical",
        "boolean",
        "numeric",
        "numeric_clamp",
    ):
        value = payload.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be a JSON object.")

    deltas = payload.get("deltas")
    if not isinstance(deltas, dict):
        raise ValueError("deltas must be a JSON object.")
    if not isinstance(deltas.get("updates"), list):
        raise ValueError("deltas.updates must be a JSON array.")
    totals_by_target = deltas.get("totals_by_target")
    if not isinstance(totals_by_target, list):
        raise ValueError("deltas.totals_by_target must be a JSON array.")
    totals_by_method = deltas.get("totals_by_method")
    if not isinstance(totals_by_method, dict):
        raise ValueError("deltas.totals_by_method must be a JSON object.")


def load_model_probabilities_raw_payload(path: Path) -> dict[str, JsonValue]:
    """Load and validate one raw model-probabilities artifact payload."""

    if not path.exists():
        raise FileNotFoundError(f"Model probabilities artifact not found: {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Model probabilities artifact payload must be a JSON object.")
    typed_payload: dict[str, JsonValue] = payload
    validate_model_probabilities_raw_payload(typed_payload)
    return typed_payload


def _resolve_timestamp(maybe_timestamp: str | None) -> str:
    if isinstance(maybe_timestamp, str) and maybe_timestamp.strip():
        return maybe_timestamp
    return datetime.now(UTC).isoformat()


def _extract_signed_delta(update: ModelUpdateRecord) -> float:
    delta = update.delta
    signed = delta.get("signed_delta")
    if isinstance(signed, (int, float)):
        return float(signed)

    total = 0.0
    for value in delta.values():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            total += float(value)
    return total


def _extract_abs_delta(update: ModelUpdateRecord) -> float:
    delta = update.delta
    absolute = delta.get("abs_delta")
    if isinstance(absolute, (int, float)):
        return float(absolute)
    return abs(_extract_signed_delta(update))


def _aggregate_deltas_by_target(
    updates: list[ModelUpdateRecord],
) -> list[dict[str, JsonValue]]:
    grouped: dict[tuple[str, str], dict[str, float | int | str]] = {}
    for update in updates:
        key = (str(update.target), str(update.method))
        row = grouped.get(key)
        if row is None:
            row = {
                "target": str(update.target),
                "method": str(update.method),
                "updates": 0,
                "signed_delta": 0.0,
                "abs_delta": 0.0,
            }
            grouped[key] = row

        row["updates"] = int(row["updates"]) + 1
        row["signed_delta"] = float(row["signed_delta"]) + _extract_signed_delta(update)
        row["abs_delta"] = float(row["abs_delta"]) + _extract_abs_delta(update)

    rows = list(grouped.values())
    rows.sort(
        key=lambda row: (
            str(row["target"]),
            str(row["method"]),
        )
    )
    return [
        {
            "target": str(row["target"]),
            "method": str(row["method"]),
            "updates": int(row["updates"]),
            "signed_delta": float(row["signed_delta"]),
            "abs_delta": float(row["abs_delta"]),
        }
        for row in rows
    ]


def _aggregate_deltas_by_method(
    updates: list[ModelUpdateRecord],
) -> dict[str, JsonValue]:
    grouped: dict[str, dict[str, float | int]] = {}
    for update in updates:
        method = str(update.method)
        row = grouped.get(method)
        if row is None:
            row = {"updates": 0, "signed_delta": 0.0, "abs_delta": 0.0}
            grouped[method] = row

        row["updates"] = int(row["updates"]) + 1
        row["signed_delta"] = float(row["signed_delta"]) + _extract_signed_delta(update)
        row["abs_delta"] = float(row["abs_delta"]) + _extract_abs_delta(update)

    return {
        method: {
            "updates": int(row["updates"]),
            "signed_delta": float(row["signed_delta"]),
            "abs_delta": float(row["abs_delta"]),
        }
        for method, row in sorted(grouped.items())
    }
