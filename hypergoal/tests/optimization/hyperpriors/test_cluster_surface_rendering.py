"""Unit tests for Stage-1 cluster surface rendering edge cases."""

from __future__ import annotations

from dataclasses import replace

import pytest

from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
    render_cluster_inventory_compact_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalClusterInventoryError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
    NestedSelectorRef,
)


_NESTED_DEPTH_LINE = (
    "Position: nested — sampled only as an internal component of OuterAlgorithm "
    "(via inner)"
)


def _nested_only_cluster() -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="nested_only_cluster",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=("InnerAlgorithm",),
        reachable_from_root=False,
        can_reach_end=False,
        min_depth_from_root=None,
        min_depth_to_end=None,
        nested_selectors=(NestedSelectorRef("OuterAlgorithm", "inner", None),),
    )


def _reachable_cluster() -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="reachable_cluster",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=("OuterAlgorithm",),
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=1,
        min_depth_to_end=2,
    )


def _empty_digest_for(cluster: ClusterDescriptor) -> dict[str, object]:
    return {
        "cluster_id": cluster.cluster_id,
        "evaluations": 0,
        "successes": 0,
        "failures": 0,
        "best_fitness": None,
        "mean_fitness": None,
        "trajectory": [],
        "algorithm_coverage_evaluated": 0,
        "algorithm_coverage_total": len(cluster.algorithm_ids),
        "algorithm_coverage_pct": 0.0,
        "algorithm_coverage_untested": len(cluster.algorithm_ids),
    }


@pytest.fixture
def mixed_surface() -> ClusterInventorySurface:
    return ClusterInventorySurface(
        run_id="run-1",
        generation=0,
        clusters=(_nested_only_cluster(), _reachable_cluster()),
        max_focused_clusters=2,
    )


def test_render_cluster_inventory_compact_text_uses_nested_label_for_unreachable_clusters(
    mixed_surface: ClusterInventorySurface,
) -> None:
    rendered = render_cluster_inventory_compact_text(
        mixed_surface, semantic_type_glossary={}
    )

    nested_block, reachable_block = rendered.split("\n\n", 1)
    assert "nested_only_cluster" in nested_block
    assert _NESTED_DEPTH_LINE in nested_block
    assert "from_root=unknown" not in nested_block

    assert "reachable_cluster" in reachable_block
    assert _NESTED_DEPTH_LINE not in reachable_block
    assert "Depth hints: from_root=1, to_end=2" in reachable_block


def test_render_cluster_cards_text_uses_nested_label_for_unreachable_clusters(
    mixed_surface: ClusterInventorySurface,
) -> None:
    digest = {
        "window_generations": None,
        "clusters": [_empty_digest_for(cluster) for cluster in mixed_surface.clusters],
    }

    rendered = render_cluster_cards_text(
        mixed_surface,
        semantic_type_glossary={},
        cluster_digest=digest,
    )

    nested_card, reachable_card = rendered.split("\n\n", 1)
    assert "=== Cluster: nested_only_cluster ===" in nested_card
    assert _NESTED_DEPTH_LINE in nested_card
    assert "from_root=unknown" not in nested_card

    assert "=== Cluster: reachable_cluster ===" in reachable_card
    assert _NESTED_DEPTH_LINE not in reachable_card
    assert "Depth: from_root=1, to_end=2" in reachable_card


def test_render_cluster_cards_text_names_every_host_and_its_gate() -> None:
    nested = replace(
        _nested_only_cluster(),
        nested_selectors=(
            NestedSelectorRef("HostA", "inner", "use_inner"),
            NestedSelectorRef("HostB", "component", None),
        ),
    )
    surface = ClusterInventorySurface(
        run_id="run-1", generation=0, clusters=(nested,), max_focused_clusters=1
    )

    rendered = render_cluster_cards_text(
        surface,
        semantic_type_glossary={},
        cluster_digest={
            "window_generations": None,
            "clusters": [_empty_digest_for(nested)],
        },
    )

    assert (
        "Position: nested — sampled only as an internal component of HostA "
        "(via inner; active only when use_inner=true); HostB (via component)"
    ) in rendered


def test_render_cluster_cards_text_rejects_nested_cluster_without_host_selector() -> (
    None
):
    nested = replace(_nested_only_cluster(), nested_selectors=())
    surface = ClusterInventorySurface(
        run_id="run-1", generation=0, clusters=(nested,), max_focused_clusters=1
    )

    with pytest.raises(HierarchicalClusterInventoryError, match="no host selector"):
        render_cluster_cards_text(
            surface,
            semantic_type_glossary={},
            cluster_digest={
                "window_generations": None,
                "clusters": [_empty_digest_for(nested)],
            },
        )
