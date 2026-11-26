"""Serialization helpers for hierarchical action surfaces."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)


def action_surface_to_payload(surface: ActionSurfaceIndex) -> dict[str, object]:
    """Serialize one typed action surface into its JSON payload."""

    targets: list[dict[str, object]] = []
    for target in surface.targets:
        if isinstance(target, CategoricalTarget):
            targets.append(
                {
                    "chunk_id": target.chunk_id,
                    "target": target.target,
                    "target_family": target.target_family,
                    "kind": target.kind,
                    "n_options": target.n_options,
                    "option_catalog": [
                        {"option_idx": option.option_idx, "label": option.label}
                        for option in target.option_catalog
                    ],
                    "ordering": {
                        "catalog_ordering": target.ordering.catalog_ordering,
                        "notes": target.ordering.notes,
                    },
                    "bounds": {},
                }
            )
        elif isinstance(target, NumericTarget):
            targets.append(
                {
                    "chunk_id": target.chunk_id,
                    "target": target.target,
                    "kind": target.kind,
                    "bounds": {
                        "mean_min": target.bounds.mean_min,
                        "mean_max": target.bounds.mean_max,
                        "dev_min": target.bounds.dev_min,
                        "dev_max": target.bounds.dev_max,
                        "clamp_min": target.bounds.clamp_min,
                        "clamp_max": target.bounds.clamp_max,
                    },
                }
            )
        elif isinstance(target, BooleanTarget):
            targets.append(
                {
                    "chunk_id": target.chunk_id,
                    "target": target.target,
                    "kind": target.kind,
                    "bounds": {
                        "p_true_min": target.bounds.p_true_min,
                        "p_true_max": target.bounds.p_true_max,
                    },
                }
            )
    return {
        "schema_version": surface.schema_version,
        "run_id": surface.run_id,
        "generation": surface.generation,
        "created_at_utc": surface.created_at_utc,
        "strategy": surface.strategy,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "label": chunk.label,
                "token_budget_hint": chunk.token_budget_hint,
                "complexity_weight": chunk.complexity_weight,
            }
            for chunk in surface.chunks
        ],
        "targets": targets,
        "budgets": {
            "max_actions": surface.budgets.max_actions,
            "strength_levels": list(surface.budgets.strength_levels),
            "max_constraints": surface.budgets.max_constraints,
            "max_resample_retries": surface.budgets.max_resample_retries,
        },
    }
