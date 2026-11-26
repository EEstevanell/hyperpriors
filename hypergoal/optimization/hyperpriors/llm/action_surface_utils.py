"""Shared action-surface helpers for Single-Chunk LLM integration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError

TargetFamily = Literal["parameter", "algorithm_global", "algorithm_edge"]


@dataclass(frozen=True, slots=True)
class TargetOptionLabelLookup:
    option_idx_by_label: dict[str, int]
    ambiguous_labels: set[str]


def normalize_option_label(value: object) -> str:
    """Normalize option labels for stable case-insensitive matching."""

    if value is None:
        return "none"
    return str(value).strip().lower()


def require_categorical_target_family(
    *,
    target_spec: Mapping[str, object],
    context: str,
) -> TargetFamily:
    """Read categorical target family or raise a typed config error."""

    target = target_spec.get("target")
    family = target_spec.get("target_family")
    if (
        isinstance(target, str)
        and isinstance(family, str)
        and family in {"parameter", "algorithm_global", "algorithm_edge"}
    ):
        return cast(TargetFamily, family)
    raise HyperpriorsConfigError(
        f"{context}: categorical target requires "
        "target_family in {'parameter','algorithm_global','algorithm_edge'}.",
        details={"target": target, "target_family": family},
    )


def build_target_option_label_lookup(
    *,
    surface_payload: Mapping[str, object],
    context: str,
) -> dict[str, TargetOptionLabelLookup]:
    """Build normalized label-to-index lookup with ambiguity tracking."""

    targets_value = surface_payload.get("targets")
    if not isinstance(targets_value, list):
        return {}

    lookup: dict[str, TargetOptionLabelLookup] = {}
    for target_spec in targets_value:
        if not isinstance(target_spec, dict):
            continue
        if target_spec.get("kind") != "categorical":
            continue
        target = target_spec.get("target")
        option_catalog = target_spec.get("option_catalog")
        if not isinstance(target, str) or not isinstance(option_catalog, list):
            continue

        _ = require_categorical_target_family(target_spec=target_spec, context=context)

        labels: dict[str, int] = {}
        ambiguous_labels: set[str] = set()
        for option in option_catalog:
            if not isinstance(option, dict):
                continue
            option_idx = option.get("option_idx")
            label = option.get("label")
            if not isinstance(option_idx, int):
                continue
            normalized = normalize_option_label("None" if label is None else label)
            if normalized in labels:
                labels.pop(normalized, None)
                ambiguous_labels.add(normalized)
                continue
            if normalized in ambiguous_labels:
                continue
            labels[normalized] = int(option_idx)
        lookup[target] = TargetOptionLabelLookup(
            option_idx_by_label=labels,
            ambiguous_labels=ambiguous_labels,
        )
    return lookup
