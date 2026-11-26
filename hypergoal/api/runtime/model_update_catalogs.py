"""Helpers for enriching model-update payloads with option catalogs."""

from __future__ import annotations

from hypergoal.observability.events import JsonValue


def extract_option_catalogs_from_surface_payload(
    payload: object,
) -> dict[str, tuple[str | None, ...]]:
    """Extract categorical target option catalogs from action-surface payload."""

    if not isinstance(payload, dict):
        raise ValueError("action_surface_index payload must be an object.")
    targets_value = payload.get("targets")
    if not isinstance(targets_value, list):
        raise ValueError("action_surface_index payload is missing targets list.")

    catalogs: dict[str, tuple[str | None, ...]] = {}
    for idx, target_spec in enumerate(targets_value):
        if not isinstance(target_spec, dict):
            raise ValueError(
                "action_surface_index targets entries must be objects. "
                f"entry_index={idx}."
            )
        if target_spec.get("kind") != "categorical":
            continue
        target_name = target_spec.get("target")
        if not isinstance(target_name, str) or not target_name:
            raise ValueError(
                "categorical action-surface target requires non-empty target string. "
                f"entry_index={idx}."
            )
        option_catalog_raw = target_spec.get("option_catalog")
        catalogs[target_name] = parse_surface_option_catalog(
            option_catalog_raw,
            field=f"targets[{idx}].option_catalog",
        )
    return catalogs


def parse_surface_option_catalog(
    value: object, *, field: str
) -> tuple[str | None, ...]:
    """Parse one categorical option-catalog payload to ordered tuple labels."""

    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list.")
    labels_by_idx: dict[int, str | None] = {}
    max_idx = -1
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{field}[{idx}] must be an object.")
        option_idx = to_int(item.get("option_idx"))
        if option_idx is None or option_idx < 0:
            raise ValueError(f"{field}[{idx}].option_idx must be an integer >= 0.")
        label_raw = item.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise ValueError(f"{field}[{idx}].label must be a string or null.")
        label = label_raw.strip() if isinstance(label_raw, str) else None
        labels_by_idx[int(option_idx)] = label if label else None
        max_idx = max(max_idx, int(option_idx))

    if max_idx < 0:
        return tuple()
    return tuple(labels_by_idx.get(index) for index in range(max_idx + 1))


def encode_option_catalog(
    catalog: tuple[str | None, ...],
) -> list[dict[str, JsonValue]]:
    """Encode option-catalog tuple to serialized payload rows."""

    return [
        {"option_idx": int(index), "label": label}
        for index, label in enumerate(catalog)
    ]


def to_int(value: object) -> int | None:
    """Coerce non-bool integers, otherwise return None."""

    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)
