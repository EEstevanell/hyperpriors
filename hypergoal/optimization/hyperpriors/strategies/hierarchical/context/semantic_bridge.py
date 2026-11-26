"""Algorithm-name normalization bridge for hierarchical Stage 2."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.semantic_bridge import (
    AlgorithmCatalogLookup,
    build_algorithm_catalog_lookup,
    canonicalize_target_for_claim_action_key,
    is_algorithm_target_name,
    is_ambiguous_algorithm_target_name,
    resolve_algorithm_target_name,
)

__all__ = [
    "AlgorithmCatalogLookup",
    "build_algorithm_catalog_lookup",
    "canonicalize_target_for_claim_action_key",
    "is_algorithm_target_name",
    "is_ambiguous_algorithm_target_name",
    "resolve_algorithm_target_name",
]
