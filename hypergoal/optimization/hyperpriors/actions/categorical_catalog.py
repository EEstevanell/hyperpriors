"""Shared categorical catalog semantics for Hyperpriors action surfaces."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import (
    CategoricalTarget,
    OptionCatalogEntry,
)


def uses_sparse_option_indices(target: CategoricalTarget) -> bool:
    """Return whether a categorical target uses canonical sparse option ids."""

    return target.target_family == "algorithm_global"


def option_label_by_idx(
    option_catalog: tuple[OptionCatalogEntry, ...],
) -> dict[int, str | None]:
    """Build an option-id lookup keyed by the catalog's declared option_idx values."""

    return {entry.option_idx: entry.label for entry in option_catalog}


def allowed_option_indices(target: CategoricalTarget) -> frozenset[int]:
    """Return the declared option ids for one categorical target."""

    return frozenset(option_label_by_idx(target.option_catalog).keys())
