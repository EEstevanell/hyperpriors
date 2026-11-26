"""Sampling summary artifact payload builder + validator.

This module intentionally uses typed validation instead of JSON Schema to avoid adding a new
optional dependency path for simple sampling debug artifacts.
"""

from __future__ import annotations

from datetime import UTC, datetime

from hypergoal.optimization.evidence.types import Generation

SAMPLING_SUMMARY_SCHEMA_VERSION = "sampling.summary"


def build_sampling_summary_payload(
    *,
    run_id: str,
    generation: Generation,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Build a deterministic `sampling_summary.json` payload for one generation."""

    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")

    counts_by_source = {"base_no_hyperpriors": 0, "hyperpriors_effective": 0}
    epsilon_greed_true = 0

    for ev in generation.evidence:
        src = str(ev.source)
        if src in counts_by_source:
            counts_by_source[src] += 1
        custom = ev.custom
        if isinstance(custom, dict) and bool(custom.get("epsilon_greed")):
            epsilon_greed_true += 1

    payload: dict[str, object] = {
        "schema_version": SAMPLING_SUMMARY_SCHEMA_VERSION,
        "run_id": run_id,
        "generation": int(generation.number),
        "created_at_utc": _timestamp_now(created_at_utc),
        "counts_by_source": dict(counts_by_source),
        "epsilon_greed_true": int(epsilon_greed_true),
    }
    validate_sampling_summary_payload(payload)
    return payload


def validate_sampling_summary_payload(payload: object) -> None:
    """Validate `sampling_summary.json` payload shape strictly."""

    if not isinstance(payload, dict):
        raise ValueError("Sampling summary payload must be a JSON object.")

    schema_version = payload.get("schema_version")
    if schema_version != SAMPLING_SUMMARY_SCHEMA_VERSION:
        raise ValueError(
            "schema_version must be "
            f"{SAMPLING_SUMMARY_SCHEMA_VERSION!r} (got {schema_version!r})."
        )

    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")

    generation = payload.get("generation")
    if not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be an integer >= 0.")

    created_at_utc = payload.get("created_at_utc")
    if not isinstance(created_at_utc, str) or not created_at_utc:
        raise ValueError("created_at_utc must be a non-empty string.")
    if not created_at_utc.endswith("Z"):
        raise ValueError("created_at_utc must use a 'Z' UTC suffix.")

    counts_by_source = payload.get("counts_by_source")
    if not isinstance(counts_by_source, dict):
        raise ValueError("counts_by_source must be a JSON object.")

    for key in ("base_no_hyperpriors", "hyperpriors_effective"):
        value = counts_by_source.get(key)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"counts_by_source[{key!r}] must be an integer >= 0.")

    epsilon_greed_true = payload.get("epsilon_greed_true")
    if not isinstance(epsilon_greed_true, int) or epsilon_greed_true < 0:
        raise ValueError("epsilon_greed_true must be an integer >= 0.")


def _timestamp_now(maybe_timestamp: str | None) -> str:
    if isinstance(maybe_timestamp, str) and maybe_timestamp.strip():
        return maybe_timestamp.strip()
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
