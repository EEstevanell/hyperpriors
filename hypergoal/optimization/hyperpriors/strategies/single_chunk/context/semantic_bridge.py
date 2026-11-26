"""Shared helpers for simplified<->canonical Single-Chunk algorithm semantics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from hypergoal.optimization.hyperpriors.llm.action_surface_utils import (
    normalize_option_label,
    require_categorical_target_family,
)
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"


@dataclass(frozen=True, slots=True)
class AlgorithmCatalogLookup:
    """Lookup built from the internal algorithm-global target catalog."""

    option_idx_by_normalized_name: dict[str, int]
    canonical_name_by_normalized_name: dict[str, str]
    canonical_name_by_option_idx: dict[int, str]
    ambiguous_normalized_names: set[str]


def build_algorithm_catalog_lookup(
    *,
    surface_payload: Mapping[str, object],
    context: str,
) -> AlgorithmCatalogLookup:
    """Build algorithm-name lookup from the internal `__ALGORITHM_GLOBAL__` target."""

    targets_value = surface_payload.get("targets")
    if not isinstance(targets_value, list):
        return AlgorithmCatalogLookup(
            option_idx_by_normalized_name={},
            canonical_name_by_normalized_name={},
            canonical_name_by_option_idx={},
            ambiguous_normalized_names=set(),
        )

    global_target: Mapping[str, object] | None = None
    for target_spec in targets_value:
        if not isinstance(target_spec, Mapping):
            continue
        if target_spec.get("kind") != "categorical":
            continue
        target_name = target_spec.get("target")
        if target_name != _GLOBAL_ALGORITHM_TARGET:
            continue
        family = require_categorical_target_family(
            target_spec=target_spec, context=context
        )
        if family != "algorithm_global":
            raise HyperpriorsConfigError(
                f"{context}: global algorithm target must use target_family='algorithm_global'.",
                details={"target": target_name, "target_family": family},
            )
        global_target = target_spec
        break

    if global_target is None:
        return AlgorithmCatalogLookup(
            option_idx_by_normalized_name={},
            canonical_name_by_normalized_name={},
            canonical_name_by_option_idx={},
            ambiguous_normalized_names=set(),
        )

    option_catalog = global_target.get("option_catalog")
    if not isinstance(option_catalog, list):
        raise HyperpriorsConfigError(
            f"{context}: global algorithm target is missing option_catalog.",
            details={"target": _GLOBAL_ALGORITHM_TARGET},
        )

    option_idx_by_normalized_name: dict[str, int] = {}
    canonical_name_by_normalized_name: dict[str, str] = {}
    canonical_name_by_option_idx: dict[int, str] = {}
    ambiguous_normalized_names: set[str] = set()

    for option in option_catalog:
        if not isinstance(option, Mapping):
            continue
        option_idx = option.get("option_idx")
        label = option.get("label")
        if not isinstance(option_idx, int):
            continue
        if not isinstance(label, str) or len(label.strip()) == 0:
            raise HyperpriorsConfigError(
                f"{context}: global algorithm options must be non-empty strings.",
                details={"target": _GLOBAL_ALGORITHM_TARGET, "option": dict(option)},
            )
        normalized = normalize_option_label(label)
        if normalized in ambiguous_normalized_names:
            continue
        if normalized in option_idx_by_normalized_name:
            option_idx_by_normalized_name.pop(normalized, None)
            canonical_name_by_normalized_name.pop(normalized, None)
            ambiguous_normalized_names.add(normalized)
            continue
        option_idx_by_normalized_name[normalized] = int(option_idx)
        canonical_name_by_normalized_name[normalized] = label
        canonical_name_by_option_idx[int(option_idx)] = label

    return AlgorithmCatalogLookup(
        option_idx_by_normalized_name=option_idx_by_normalized_name,
        canonical_name_by_normalized_name=canonical_name_by_normalized_name,
        canonical_name_by_option_idx=canonical_name_by_option_idx,
        ambiguous_normalized_names=ambiguous_normalized_names,
    )


def is_algorithm_target_name(
    *,
    target_name: str,
    lookup: AlgorithmCatalogLookup,
) -> bool:
    normalized = normalize_option_label(target_name)
    return (
        normalized in lookup.option_idx_by_normalized_name
        or normalized in lookup.ambiguous_normalized_names
    )


def is_ambiguous_algorithm_target_name(
    *,
    target_name: str,
    lookup: AlgorithmCatalogLookup,
) -> bool:
    return normalize_option_label(target_name) in lookup.ambiguous_normalized_names


def resolve_algorithm_target_name(
    *,
    target_name: str,
    lookup: AlgorithmCatalogLookup,
) -> tuple[int, str] | None:
    """Resolve simplified algorithm target name to (option_idx, canonical_label)."""

    normalized = normalize_option_label(target_name)
    if normalized in lookup.ambiguous_normalized_names:
        return None
    option_idx = lookup.option_idx_by_normalized_name.get(normalized)
    if option_idx is None:
        return None
    canonical = lookup.canonical_name_by_normalized_name.get(normalized)
    if not isinstance(canonical, str):
        return None
    return int(option_idx), canonical


def canonicalize_target_for_claim_action_key(
    *,
    target: str,
    lookup: AlgorithmCatalogLookup,
) -> str:
    """Map simplified algorithm targets to canonical global target for key matching."""

    if is_algorithm_target_name(target_name=target, lookup=lookup):
        return _GLOBAL_ALGORITHM_TARGET
    return target
