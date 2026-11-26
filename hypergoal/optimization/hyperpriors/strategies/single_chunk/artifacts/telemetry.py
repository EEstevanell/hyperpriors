"""Compact Single-Chunk Hyperpriors generation telemetry helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from hypergoal.observability.events import JsonValue
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.semantic_bridge import (
    build_algorithm_catalog_lookup,
    is_algorithm_target_name,
)

_SUPPORTED_SUPPORT_CLASSES = frozenset({"supported", "contradicted", "inconclusive"})


def build_single_chunk_generation_telemetry(
    *,
    backend: str,
    surface_payload: Mapping[str, object],
    analysis_payload: Mapping[str, object],
    compile_report: Mapping[str, object],
    proposed_envelope_payload: Mapping[str, object],
    llm_response_meta: Mapping[str, object] | None,
) -> dict[str, JsonValue]:
    """Build one bounded generation-level telemetry payload for Single-Chunk."""

    resolved_exploit_claims = _claim_list(
        analysis_payload.get("resolved_exploit_claims")
    )
    resolved_explore_claims = _claim_list(
        analysis_payload.get("resolved_explore_claims")
    )
    resolved_claims = [
        *resolved_exploit_claims,
        *resolved_explore_claims,
    ]
    algorithm_lookup = build_algorithm_catalog_lookup(
        surface_payload=surface_payload,
        context="build_single_chunk_generation_telemetry",
    )

    supported_claim_count = 0
    contradicted_claim_count = 0
    inconclusive_claim_count = 0
    avoid_claim_count = 0
    parameter_claim_count = 0
    algorithm_claim_count = 0

    for claim in resolved_claims:
        support_class = claim.get("support_class")
        if support_class == "supported":
            supported_claim_count += 1
        elif support_class == "contradicted":
            contradicted_claim_count += 1
        elif support_class == "inconclusive":
            inconclusive_claim_count += 1
        elif support_class is not None:
            raise ValueError(
                "resolved claim support_class must be one of "
                f"{sorted(_SUPPORTED_SUPPORT_CLASSES)!r} (got {support_class!r})."
            )

        advice_type = _advice_type(claim)
        if advice_type == "AvoidCategorical":
            avoid_claim_count += 1

        target = claim.get("target")
        if isinstance(target, str) and is_algorithm_target_name(
            target_name=target,
            lookup=algorithm_lookup,
        ):
            algorithm_claim_count += 1
        else:
            parameter_claim_count += 1

    actions = _action_list(proposed_envelope_payload.get("actions"))
    compiled_avoid_count = sum(
        1 for action in actions if action.get("type") == "AvoidCategorical"
    )

    payload: dict[str, JsonValue] = {
        "backend": backend,
        "analysis_call_count": 1,
        "analysis_claims_total": _int_or_default(
            compile_report.get("analysis_claims_total"),
            default=len(resolved_claims),
        ),
        "exploit_claim_count": len(resolved_exploit_claims),
        "explore_claim_count": len(resolved_explore_claims),
        "supported_claim_count": supported_claim_count,
        "contradicted_claim_count": contradicted_claim_count,
        "inconclusive_claim_count": inconclusive_claim_count,
        "avoid_claim_count": avoid_claim_count,
        "parameter_claim_count": parameter_claim_count,
        "algorithm_claim_count": algorithm_claim_count,
        "compiled_action_count": len(actions),
        "compiled_avoid_count": compiled_avoid_count,
        "filtered_contradicted_exploit_count": _int_or_default(
            compile_report.get("contradicted_exploit_claims_filtered_total"),
            default=0,
        ),
        "supported_claim_usage_ratio": _float_or_none(
            compile_report.get("supported_claim_usage_ratio")
        ),
    }
    if backend == "llm":
        payload["llm"] = _build_llm_summary(llm_response_meta=llm_response_meta)
    return payload


def _claim_list(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [claim for claim in value if isinstance(claim, Mapping)]


def _action_list(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [action for action in value if isinstance(action, Mapping)]


def _advice_type(claim: Mapping[str, object]) -> str | None:
    advice = claim.get("advice")
    if not isinstance(advice, Mapping):
        return None
    advice_type = advice.get("type")
    return advice_type if isinstance(advice_type, str) else None


def _build_llm_summary(
    *,
    llm_response_meta: Mapping[str, object] | None,
) -> dict[str, JsonValue]:
    meta = llm_response_meta if isinstance(llm_response_meta, Mapping) else {}
    usage = meta.get("usage")
    usage_mapping = usage if isinstance(usage, Mapping) else {}
    return {
        "prompt_tokens": _int_or_none(usage_mapping.get("prompt_tokens")),
        "completion_tokens": _int_or_none(usage_mapping.get("completion_tokens")),
        "total_tokens": _int_or_none(usage_mapping.get("total_tokens")),
        "request_count": _int_or_none(meta.get("request_count")),
        "retry_count": _int_or_none(meta.get("retry_count")),
        "parse_success": _bool_or_none(meta.get("parse_success")),
        "validation_success": _bool_or_none(meta.get("validation_success")),
        "provider_error_count": _int_or_none(meta.get("provider_error_count")),
        "latency_ms": _float_or_none(meta.get("latency_ms")),
    }


def _int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    return None


def _int_or_default(value: object, *, default: int) -> int:
    normalized = _int_or_none(value)
    return default if normalized is None else normalized


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _bool_or_none(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    return None
