"""Stage-1-local normalization for hierarchical cluster assessment payloads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

_EXPLORATORY_ALGORITHM_QUOTA = 2

_SYNTHESIZED_FIELD_TEXT = (
    "Runtime normalization synthesized this field because the model left it blank."
)
_SYNTHESIZED_RATIONALE_TEXT = (
    "Runtime normalization synthesized this rationale because the model left it blank."
)
_OMITTED_CLUSTER_RATIONALE = (
    "Runtime normalization treated this omitted cluster as excluded."
)
_FOCUSED_OVERFLOW_RATIONALE = (
    "Runtime normalization moved this cluster to excluded because focused routing "
    "exceeded the available Stage-1 capacity."
)
_EXPLORATORY_OVERFLOW_RATIONALE = (
    "Runtime normalization moved this cluster to excluded because exploratory "
    "routing exceeded the remaining Stage-1 algorithm budget."
)


@dataclass(frozen=True, slots=True)
class ClusterAssessmentNormalizationResult:
    normalized_payload: dict[str, object]
    changed: bool
    report: dict[str, object] | None = None


def normalize_cluster_assessment_payload(
    *,
    payload: Mapping[str, object],
    known_cluster_ids: tuple[str, ...],
    max_focused_clusters: int,
    max_algorithm_actions: int,
    max_parameter_actions: int,
) -> ClusterAssessmentNormalizationResult:
    """Normalize schema-valid Stage-1 routing into a strict runtime-owned form."""

    raw_payload = _copy_payload(payload, trim_strings=False)
    working_payload = _copy_payload(payload, trim_strings=True)
    known_cluster_id_set = set(known_cluster_ids)
    seen_cluster_ids: set[str] = set()

    dropped_unknown_entries: list[dict[str, object]] = []
    dropped_duplicate_entries: list[dict[str, object]] = []
    dropped_invalid_focused_entries: list[dict[str, object]] = []
    trimmed_focused_entries: list[dict[str, object]] = []
    trimmed_exploratory_entries: list[dict[str, object]] = []
    backfilled_excluded_clusters: list[str] = []
    synthesized_fields: list[dict[str, object]] = []
    renormalized_focused_priority_ratios: list[str] = []

    focused_entries = _normalized_entries(
        items=working_payload["focused_clusters"],
        bucket="focused_clusters",
    )
    exploratory_entries = _normalized_entries(
        items=working_payload["exploratory_clusters"],
        bucket="exploratory_clusters",
    )
    excluded_entries = _normalized_entries(
        items=working_payload["excluded_clusters"],
        bucket="excluded_clusters",
    )

    kept_focused: list[dict[str, object]] = []
    for entry in focused_entries:
        cluster_id = entry["cluster_id"]
        if cluster_id not in known_cluster_id_set:
            dropped_unknown_entries.append(
                {
                    "bucket": "focused_clusters",
                    "cluster_id": cluster_id,
                    "entry": dict(entry),
                }
            )
            continue
        if cluster_id in seen_cluster_ids:
            dropped_duplicate_entries.append(
                {
                    "bucket": "focused_clusters",
                    "cluster_id": cluster_id,
                    "entry": dict(entry),
                }
            )
            continue
        priority_ratio = entry["priority_ratio"]
        if not _is_numeric(priority_ratio):
            dropped_invalid_focused_entries.append(
                {
                    "cluster_id": cluster_id,
                    "reason": "non_numeric_priority_ratio",
                    "entry": dict(entry),
                }
            )
            continue
        normalized_ratio = float(priority_ratio)
        if not 0.0 <= normalized_ratio <= 1.0:
            dropped_invalid_focused_entries.append(
                {
                    "cluster_id": cluster_id,
                    "reason": "priority_ratio_out_of_bounds",
                    "entry": dict(entry),
                }
            )
            continue
        rationale = _normalized_rationale(
            rationale=entry["rationale"],
            bucket="focused_clusters",
            cluster_id=cluster_id,
            synthesized_fields=synthesized_fields,
        )
        seen_cluster_ids.add(cluster_id)
        kept_focused.append(
            {
                "cluster_id": cluster_id,
                "priority_ratio": normalized_ratio,
                "rationale": rationale,
            }
        )

    kept_exploratory = _collect_nonfocused_entries(
        entries=exploratory_entries,
        bucket="exploratory_clusters",
        known_cluster_id_set=known_cluster_id_set,
        seen_cluster_ids=seen_cluster_ids,
        dropped_unknown_entries=dropped_unknown_entries,
        dropped_duplicate_entries=dropped_duplicate_entries,
        synthesized_fields=synthesized_fields,
    )
    kept_excluded = _collect_nonfocused_entries(
        entries=excluded_entries,
        bucket="excluded_clusters",
        known_cluster_id_set=known_cluster_id_set,
        seen_cluster_ids=seen_cluster_ids,
        dropped_unknown_entries=dropped_unknown_entries,
        dropped_duplicate_entries=dropped_duplicate_entries,
        synthesized_fields=synthesized_fields,
    )

    reasoning = _normalized_text_field(
        value=working_payload["reasoning"],
        field_name="reasoning",
        synthesized_fields=synthesized_fields,
    )
    summary = _normalized_text_field(
        value=working_payload["cluster_assessment_summary"],
        field_name="cluster_assessment_summary",
        synthesized_fields=synthesized_fields,
    )

    focused_capacity = min(
        max_focused_clusters,
        max_algorithm_actions,
        max_parameter_actions,
    )
    if len(kept_focused) > focused_capacity:
        ranked_focused = sorted(
            kept_focused,
            key=lambda item: (-float(item["priority_ratio"]), str(item["cluster_id"])),
        )
        kept_focused = ranked_focused[:focused_capacity]
        overflow_focused = ranked_focused[focused_capacity:]
        for entry in overflow_focused:
            trimmed_focused_entries.append(dict(entry))
            kept_excluded.append(
                {
                    "cluster_id": entry["cluster_id"],
                    "rationale": _FOCUSED_OVERFLOW_RATIONALE,
                }
            )

    if kept_focused:
        priority_sum = sum(float(item["priority_ratio"]) for item in kept_focused)
        if priority_sum > 0.0:
            normalized_focused = []
            for entry in kept_focused:
                normalized_focused.append(
                    {
                        "cluster_id": entry["cluster_id"],
                        "priority_ratio": float(entry["priority_ratio"]) / priority_sum,
                        "rationale": entry["rationale"],
                    }
                )
            kept_focused = normalized_focused
        else:
            uniform_ratio = 1.0 / len(kept_focused)
            renormalized_focused_priority_ratios = [
                str(entry["cluster_id"]) for entry in kept_focused
            ]
            kept_focused = [
                {
                    "cluster_id": entry["cluster_id"],
                    "priority_ratio": uniform_ratio,
                    "rationale": entry["rationale"],
                }
                for entry in kept_focused
            ]

    exploratory_survivors: list[dict[str, object]] = []
    remaining_algorithm_after_focused_seed = max_algorithm_actions - len(kept_focused)
    for entry in kept_exploratory:
        if remaining_algorithm_after_focused_seed >= _EXPLORATORY_ALGORITHM_QUOTA:
            exploratory_survivors.append(dict(entry))
            remaining_algorithm_after_focused_seed -= _EXPLORATORY_ALGORITHM_QUOTA
            continue
        trimmed_exploratory_entries.append(dict(entry))
        kept_excluded.append(
            {
                "cluster_id": entry["cluster_id"],
                "rationale": _EXPLORATORY_OVERFLOW_RATIONALE,
            }
        )

    assigned_cluster_ids = {
        str(entry["cluster_id"])
        for entry in (*kept_focused, *exploratory_survivors, *kept_excluded)
    }
    for cluster_id in known_cluster_ids:
        if cluster_id in assigned_cluster_ids:
            continue
        backfilled_excluded_clusters.append(cluster_id)
        kept_excluded.append(
            {
                "cluster_id": cluster_id,
                "rationale": _OMITTED_CLUSTER_RATIONALE,
            }
        )

    normalized_payload = {
        "reasoning": reasoning,
        "focused_clusters": kept_focused,
        "exploratory_clusters": exploratory_survivors,
        "excluded_clusters": kept_excluded,
        "cluster_assessment_summary": summary,
        "confidence": working_payload["confidence"],
    }
    changed = normalized_payload != raw_payload
    if not changed:
        return ClusterAssessmentNormalizationResult(
            normalized_payload=normalized_payload,
            changed=False,
            report=None,
        )
    report = {
        "dropped_unknown_entries": dropped_unknown_entries,
        "dropped_duplicate_entries": dropped_duplicate_entries,
        "dropped_invalid_focused_entries": dropped_invalid_focused_entries,
        "trimmed_focused_entries": trimmed_focused_entries,
        "trimmed_exploratory_entries": trimmed_exploratory_entries,
        "backfilled_excluded_clusters": backfilled_excluded_clusters,
        "synthesized_fields": synthesized_fields,
        "renormalized_focused_priority_ratios": renormalized_focused_priority_ratios,
    }
    return ClusterAssessmentNormalizationResult(
        normalized_payload=normalized_payload,
        changed=True,
        report=report,
    )


def _copy_payload(
    payload: Mapping[str, object], *, trim_strings: bool
) -> dict[str, object]:
    return {
        "reasoning": _copy_scalar(payload.get("reasoning"), trim_strings=trim_strings),
        "focused_clusters": _copy_entries(
            payload.get("focused_clusters"), trim_strings=trim_strings
        ),
        "exploratory_clusters": _copy_entries(
            payload.get("exploratory_clusters"), trim_strings=trim_strings
        ),
        "excluded_clusters": _copy_entries(
            payload.get("excluded_clusters"), trim_strings=trim_strings
        ),
        "cluster_assessment_summary": _copy_scalar(
            payload.get("cluster_assessment_summary"),
            trim_strings=trim_strings,
        ),
        "confidence": payload.get("confidence"),
    }


def _copy_entries(value: object, *, trim_strings: bool) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    entries: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        copied: dict[str, object] = {}
        for key, entry_value in item.items():
            copied[str(key)] = _copy_scalar(entry_value, trim_strings=trim_strings)
        entries.append(copied)
    return entries


def _copy_scalar(value: object, *, trim_strings: bool) -> object:
    if trim_strings and isinstance(value, str):
        return value.strip()
    return value


def _normalized_entries(
    *,
    items: object,
    bucket: str,
) -> list[dict[str, object]]:
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        entry = {
            "bucket": bucket,
            "cluster_id": item.get("cluster_id"),
            "rationale": item.get("rationale"),
        }
        if bucket == "focused_clusters":
            entry["priority_ratio"] = item.get("priority_ratio")
        normalized.append(entry)
    return normalized


def _collect_nonfocused_entries(
    *,
    entries: list[dict[str, object]],
    bucket: str,
    known_cluster_id_set: set[str],
    seen_cluster_ids: set[str],
    dropped_unknown_entries: list[dict[str, object]],
    dropped_duplicate_entries: list[dict[str, object]],
    synthesized_fields: list[dict[str, object]],
) -> list[dict[str, object]]:
    kept_entries: list[dict[str, object]] = []
    for entry in entries:
        cluster_id = entry["cluster_id"]
        if cluster_id not in known_cluster_id_set:
            dropped_unknown_entries.append(
                {
                    "bucket": bucket,
                    "cluster_id": cluster_id,
                    "entry": dict(entry),
                }
            )
            continue
        if cluster_id in seen_cluster_ids:
            dropped_duplicate_entries.append(
                {
                    "bucket": bucket,
                    "cluster_id": cluster_id,
                    "entry": dict(entry),
                }
            )
            continue
        rationale = _normalized_rationale(
            rationale=entry["rationale"],
            bucket=bucket,
            cluster_id=cluster_id,
            synthesized_fields=synthesized_fields,
        )
        seen_cluster_ids.add(cluster_id)
        kept_entries.append(
            {
                "cluster_id": cluster_id,
                "rationale": rationale,
            }
        )
    return kept_entries


def _normalized_text_field(
    *,
    value: object,
    field_name: str,
    synthesized_fields: list[dict[str, object]],
) -> str:
    if isinstance(value, str) and value:
        return value
    synthesized_fields.append({"field": field_name})
    return _SYNTHESIZED_FIELD_TEXT


def _normalized_rationale(
    *,
    rationale: object,
    bucket: str,
    cluster_id: object,
    synthesized_fields: list[dict[str, object]],
) -> str:
    if isinstance(rationale, str) and rationale:
        return rationale
    synthesized_fields.append(
        {
            "field": "rationale",
            "bucket": bucket,
            "cluster_id": cluster_id,
        }
    )
    return _SYNTHESIZED_RATIONALE_TEXT


def _is_numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
