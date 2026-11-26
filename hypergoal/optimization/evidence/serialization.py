"""Serialization helpers for Evidence types."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Mapping, cast

from hypergoal.optimization.evidence.types import (
    ExecutionStatusStr,
    Generation,
    JsonScalar,
    JsonValue,
    PipelineEvidence,
)
from hypergoal.optimization.sampling.trace import SamplerTrace

logger = logging.getLogger(__name__)

_STATUS_VALUES = {
    "SUCCESS",
    "TIMEOUT",
    "OOM",
    "CRASH",
    "ERROR",
    "REJECTED",
}
_PIPELINE_JSON_WARN_BYTES = 50_000


def pipeline_evidence_to_dict(evidence: PipelineEvidence) -> dict[str, JsonValue]:
    """Serialize PipelineEvidence to a JSON-ready dict."""

    _validate_pipeline_evidence(evidence)
    pipeline_json = _ensure_pipeline_json(evidence.pipeline_json, "pipeline_json")
    _warn_if_large_pipeline_json(
        pipeline_json,
        evaluation_id=evidence.evaluation_id,
        pipeline_hash=evidence.pipeline_hash,
    )
    fitness: JsonValue = None
    if evidence.fitness is not None:
        fitness = [cast(JsonValue, float(value)) for value in evidence.fitness]

    sampler_trace: dict[str, JsonValue] = {
        key: cast(JsonValue, value) for key, value in evidence.sampler_trace.items()
    }
    observations = _json_scalar_dict(evidence.observations)
    telemetry_summary = _json_scalar_dict(evidence.telemetry_summary)
    custom = _json_scalar_dict(evidence.custom)
    telemetry_ref: JsonValue = (
        None
        if evidence.telemetry_ref is None
        else _json_scalar_dict(evidence.telemetry_ref)
    )

    return {
        "run_id": evidence.run_id,
        "evaluation_id": evidence.evaluation_id,
        "evaluation_seq": evidence.evaluation_seq,
        "generation": evidence.generation,
        "pipeline_repr": evidence.pipeline_repr,
        "pipeline_json": pipeline_json,
        "pipeline_hash": evidence.pipeline_hash,
        "source": evidence.source,
        "sampler_trace": sampler_trace,
        "status": evidence.status,
        "fitness": fitness,
        "observations": observations,
        "error_type": evidence.error_type,
        "error_message": evidence.error_message,
        "error_traceback": evidence.error_traceback,
        "timestamp": _format_timestamp(evidence.timestamp),
        "telemetry_ref": telemetry_ref,
        "telemetry_summary": telemetry_summary,
        "custom": custom,
    }


def pipeline_evidence_from_dict(data: Mapping[str, JsonValue]) -> PipelineEvidence:
    """Deserialize PipelineEvidence from a JSON-ready dict."""

    payload = _ensure_mapping(data, "PipelineEvidence")
    _ensure_allowed_keys(
        payload,
        {
            "run_id",
            "evaluation_id",
            "evaluation_seq",
            "generation",
            "pipeline_repr",
            "pipeline_json",
            "pipeline_hash",
            "source",
            "sampler_trace",
            "status",
            "fitness",
            "observations",
            "error_type",
            "error_message",
            "error_traceback",
            "timestamp",
            "telemetry_ref",
            "telemetry_summary",
            "custom",
        },
    )

    run_id = _ensure_str(payload.get("run_id"), "run_id")
    evaluation_id = _ensure_str(payload.get("evaluation_id"), "evaluation_id")
    evaluation_seq = _ensure_optional_int(
        payload.get("evaluation_seq"), "evaluation_seq"
    )
    generation = _ensure_int(payload.get("generation"), "generation")
    pipeline_repr = _ensure_str(payload.get("pipeline_repr"), "pipeline_repr")
    pipeline_json = _ensure_pipeline_json(payload.get("pipeline_json"), "pipeline_json")
    pipeline_hash = _ensure_str(payload.get("pipeline_hash"), "pipeline_hash")
    source = _ensure_source(payload.get("source"), "source")
    sampler_trace = _ensure_sampler_trace(payload.get("sampler_trace"), "sampler_trace")
    status = _ensure_status(payload.get("status"), "status")
    fitness = _ensure_fitness(payload.get("fitness"), "fitness")
    observations = _ensure_scalar_dict(payload.get("observations"), "observations")
    error_type = _ensure_optional_str(payload.get("error_type"), "error_type")
    error_message = _ensure_optional_str(payload.get("error_message"), "error_message")
    error_traceback = _ensure_optional_str(
        payload.get("error_traceback"), "error_traceback"
    )
    timestamp = _parse_timestamp(payload.get("timestamp"), "timestamp")
    telemetry_ref = _ensure_optional_scalar_dict(
        payload.get("telemetry_ref"), "telemetry_ref"
    )
    telemetry_summary = _ensure_scalar_dict_or_empty(
        payload.get("telemetry_summary"), "telemetry_summary"
    )
    custom = _ensure_scalar_dict_or_empty(payload.get("custom"), "custom")

    return PipelineEvidence(
        run_id=run_id,
        evaluation_id=evaluation_id,
        generation=generation,
        evaluation_seq=evaluation_seq,
        pipeline_repr=pipeline_repr,
        pipeline_json=pipeline_json,
        pipeline_hash=pipeline_hash,
        source=source,
        sampler_trace=sampler_trace,
        status=status,
        fitness=fitness,
        observations=observations,
        error_type=error_type,
        error_message=error_message,
        error_traceback=error_traceback,
        timestamp=timestamp,
        telemetry_ref=telemetry_ref,
        telemetry_summary=telemetry_summary,
        custom=custom,
    )


def generation_to_dict(generation: Generation) -> dict[str, JsonValue]:
    """Serialize Generation to a JSON-ready dict."""

    if not isinstance(generation, Generation):
        raise ValueError("generation must be a Generation.")
    return {
        "number": generation.number,
        "evidence": [pipeline_evidence_to_dict(e) for e in generation.evidence],
    }


def generation_from_dict(data: Mapping[str, JsonValue]) -> Generation:
    """Deserialize Generation from a JSON-ready dict."""

    payload = _ensure_mapping(data, "Generation")
    _ensure_allowed_keys(payload, {"number", "evidence"})
    number = _ensure_int(payload.get("number"), "number")
    evidence_raw = payload.get("evidence")
    if not isinstance(evidence_raw, list):
        raise ValueError("evidence must be a list.")

    evidence_list: list[PipelineEvidence] = []
    for idx, item in enumerate(evidence_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"evidence[{idx}] must be a mapping.")
        evidence_list.append(pipeline_evidence_from_dict(item))

    return Generation(number=number, evidence=tuple(evidence_list))


def _validate_pipeline_evidence(evidence: PipelineEvidence) -> None:
    _ensure_str(evidence.run_id, "run_id")
    _ensure_str(evidence.evaluation_id, "evaluation_id")
    _ensure_optional_int(evidence.evaluation_seq, "evaluation_seq")
    _ensure_int(evidence.generation, "generation")
    _ensure_str(evidence.pipeline_repr, "pipeline_repr")
    _ensure_pipeline_json(evidence.pipeline_json, "pipeline_json")
    _ensure_str(evidence.pipeline_hash, "pipeline_hash")
    _ensure_source(evidence.source, "source")
    _ensure_sampler_trace(evidence.sampler_trace, "sampler_trace")
    _ensure_status(evidence.status, "status")
    _ensure_fitness(evidence.fitness, "fitness")
    _ensure_scalar_dict(evidence.observations, "observations")
    _ensure_optional_str(evidence.error_type, "error_type")
    _ensure_optional_str(evidence.error_message, "error_message")
    _ensure_optional_str(evidence.error_traceback, "error_traceback")
    _format_timestamp(evidence.timestamp)
    _ensure_optional_scalar_dict(evidence.telemetry_ref, "telemetry_ref")
    _ensure_scalar_dict(evidence.telemetry_summary, "telemetry_summary")
    _ensure_scalar_dict(evidence.custom, "custom")


def _warn_if_large_pipeline_json(
    pipeline_json: dict[str, JsonValue], *, evaluation_id: str, pipeline_hash: str
) -> None:
    try:
        size = len(json.dumps(pipeline_json, sort_keys=True, allow_nan=True))
    except (TypeError, ValueError):
        # Validation should have already run; avoid raising from a warning helper.
        return
    if size > _PIPELINE_JSON_WARN_BYTES:
        logger.warning(
            "Large pipeline_json persisted in evidence (%d bytes): evaluation_id=%s pipeline_hash=%s",
            size,
            evaluation_id,
            pipeline_hash,
        )


def _ensure_allowed_keys(payload: Mapping[str, JsonValue], allowed: set[str]) -> None:
    extra = set(payload.keys()) - allowed
    if extra:
        raise ValueError(f"Unexpected keys in payload: {sorted(extra)}")


def _json_scalar_dict(values: Mapping[str, JsonScalar]) -> dict[str, JsonValue]:
    return {str(key): cast(JsonValue, value) for key, value in values.items()}


def _ensure_mapping(value: object, label: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} payload must be a mapping.")
    return value


def _ensure_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")
    return value


def _ensure_optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _ensure_str(value, field)


def _ensure_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int.")
    return value


def _ensure_optional_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    return _ensure_int(value, field)


def _ensure_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")
    return float(value)


def _ensure_status(value: object, field: str) -> ExecutionStatusStr:
    status = _ensure_str(value, field)
    if status not in _STATUS_VALUES:
        raise ValueError(f"{field} must be one of {sorted(_STATUS_VALUES)}.")
    return cast(ExecutionStatusStr, status)


def _ensure_source(value: object, field: str) -> str:
    return _ensure_str(value, field)


def _ensure_sampler_trace(value: object, field: str) -> SamplerTrace:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping.")
    trace: SamplerTrace = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{field} keys must be strings.")
        if isinstance(item, bool):
            trace[key] = item
        elif isinstance(item, (int, float, str)):
            trace[key] = item
        else:
            raise ValueError(
                f"{field} values must be str, int, float, or bool (key={key!r})."
            )
    return trace


def _ensure_fitness(value: object, field: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_ensure_number(item, f"{field}[]") for item in value)
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list or None.")
    return tuple(_ensure_number(item, f"{field}[]") for item in value)


def _ensure_scalar_dict(value: object, field: str) -> dict[str, JsonScalar]:
    if value is None:
        raise ValueError(f"{field} must be a mapping.")
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping.")
    result: dict[str, JsonScalar] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{field} keys must be strings.")
        _ensure_json_scalar(item, f"{field}[{key!r}]")
        result[key] = cast(JsonScalar, item)
    return result


def _ensure_scalar_dict_or_empty(value: object, field: str) -> dict[str, JsonScalar]:
    if value is None:
        return {}
    return _ensure_scalar_dict(value, field)


def _ensure_optional_scalar_dict(
    value: object, field: str
) -> dict[str, JsonScalar] | None:
    if value is None:
        return None
    return _ensure_scalar_dict(value, field)


def _ensure_json_scalar(value: object, field: str) -> JsonScalar:
    if value is None or isinstance(value, (str, int, float, bool)):
        return cast(JsonScalar, value)
    raise ValueError(f"{field} must be a JSON scalar.")


def _format_timestamp(value: object) -> str:
    if not isinstance(value, datetime):
        raise ValueError("timestamp must be a datetime.")
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("timestamp must be timezone-aware.")
    return value.isoformat()


def _parse_timestamp(value: object, field: str) -> datetime:
    raw = _ensure_str(value, field)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field} must be RFC3339/ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise ValueError(f"{field} must be timezone-aware.")
    return parsed


def _ensure_json_value(value: object, field: str) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return cast(JsonValue, value)
    if isinstance(value, list):
        return [_ensure_json_value(item, f"{field}[]") for item in value]
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} keys must be strings.")
            result[key] = _ensure_json_value(item, f"{field}[{key!r}]")
        return result
    raise ValueError(f"{field} must be a JSON value.")


def _ensure_pipeline_json(value: object, field: str) -> dict[str, JsonValue]:
    payload = _ensure_mapping(value, field)
    pipeline_json = cast(dict[str, JsonValue], _ensure_json_value(payload, field))

    algorithms_raw = pipeline_json.get("algorithms")
    if not isinstance(algorithms_raw, list):
        raise ValueError(f"{field}.algorithms must be a list.")

    for idx, item in enumerate(algorithms_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field}.algorithms[{idx}] must be a mapping.")
        name = item.get("name")
        module = item.get("module")
        params = item.get("params")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"{field}.algorithms[{idx}].name must be a non-empty string."
            )
        if not isinstance(module, str) or not module:
            raise ValueError(
                f"{field}.algorithms[{idx}].module must be a non-empty string."
            )
        if not isinstance(params, Mapping):
            raise ValueError(f"{field}.algorithms[{idx}].params must be a mapping.")
        _ = _ensure_json_value(params, f"{field}.algorithms[{idx}].params")

    return pipeline_json
