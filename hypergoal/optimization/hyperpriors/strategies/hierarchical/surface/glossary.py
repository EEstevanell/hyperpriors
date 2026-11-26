"""Semantic glossary and cluster text helpers for hierarchical Stage 1."""

from __future__ import annotations

import re

from hypergoal.core.grammar.prefix_graph import PrefixGraph
from hypergoal.core.registry.search_registry_manifest import (
    build_search_registry_manifest_from_graph,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    format_generation_range,
    read_generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.type_signatures import (
    resolve_semantic_type_signature,
    semantic_type_slug,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalClusterInventoryError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    render_change_lines,
    render_failure_attribution_text,
    render_optional_metric,
    render_optional_int,
    render_top_failure_message_line,
    render_trajectory_lines,
    should_render_delta_block,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
    SemanticTypeSignature,
)

_CAMEL_WORD_RE = re.compile(r"(?<!^)(?=[A-Z])")


def build_semantic_type_glossary_payload(
    *,
    graph: PrefixGraph,
) -> dict[str, object]:
    """Build a prompt-facing semantic type glossary for active graph types."""

    entries_by_slug: dict[str, dict[str, object]] = {}
    search_registry_manifest = build_search_registry_manifest_from_graph(graph)
    for algorithm in sorted(
        search_registry_manifest.algorithms,
        key=lambda item: (
            item.algorithm_id,
            item.module,
            item.qualname,
        ),
    ):
        for semantic_type in (*algorithm.input_types, algorithm.output_type):
            slug = semantic_type_slug(semantic_type)
            if slug in entries_by_slug:
                continue
            signature = resolve_semantic_type_signature(semantic_type)
            entries_by_slug[slug] = {
                "slug": slug,
                "display_name": signature.name,
                "description": _describe_semantic_type_signature(signature),
            }
    return {
        "semantic_types": [entries_by_slug[slug] for slug in sorted(entries_by_slug)]
    }


def render_cluster_inventory_compact_text(
    surface: ClusterInventorySurface,
    *,
    semantic_type_glossary: dict[str, object],
) -> str:
    """Render the Stage-1 cluster inventory with readable semantic context."""

    semantic_entries = semantic_type_glossary.get("semantic_types")
    description_lookup: dict[str, str] = {}
    if isinstance(semantic_entries, list):
        for entry in semantic_entries:
            if not isinstance(entry, dict):
                continue
            slug = entry.get("slug")
            display_name = entry.get("display_name")
            description = entry.get("description")
            if (
                isinstance(slug, str)
                and isinstance(display_name, str)
                and isinstance(description, str)
            ):
                description_lookup[slug] = f"{display_name}: {description}"

    blocks: list[str] = []
    for cluster in surface.clusters:
        input_types = (
            ", ".join(
                _describe_semantic_slug(slug, description_lookup)
                for slug in cluster.normalized_input_types
            )
            if len(cluster.normalized_input_types) > 0
            else "no input"
        )
        output_type = _describe_semantic_slug(
            cluster.normalized_output_type, description_lookup
        )
        depth_line = (
            render_nested_position_line(cluster)
            if not cluster.reachable_from_root
            else (
                "Depth hints: "
                f"from_root={render_optional_int(cluster.min_depth_from_root)}, "
                f"to_end={render_optional_int(cluster.min_depth_to_end)}"
            )
        )
        blocks.append(
            "\n".join(
                (
                    f"Cluster: {cluster.cluster_id}",
                    f"Semantic flow: {input_types} -> {output_type}",
                    f"Algorithms: {', '.join(cluster.algorithm_ids)}",
                    (
                        "Reachability: "
                        f"from_root={_yes_no(cluster.reachable_from_root)}, "
                        f"to_end={_yes_no(cluster.can_reach_end)}"
                    ),
                    depth_line,
                )
            )
        )
    return "\n\n".join(blocks)


def render_cluster_cards_text(
    surface: ClusterInventorySurface,
    *,
    semantic_type_glossary: dict[str, object],
    cluster_digest: dict[str, object],
    max_algorithm_names: int = 5,
) -> str:
    """Render unified cluster cards merging inventory and evidence for Stage-1 prompts."""

    _ = max_algorithm_names

    semantic_entries = semantic_type_glossary.get("semantic_types")
    display_lookup: dict[str, str] = {}
    if isinstance(semantic_entries, list):
        for entry in semantic_entries:
            if not isinstance(entry, dict):
                continue
            slug = entry.get("slug")
            display_name = entry.get("display_name")
            if isinstance(slug, str) and isinstance(display_name, str):
                display_lookup[slug] = display_name

    digest_by_cluster: dict[str, dict[str, object]] = {}
    digest_clusters = cluster_digest.get("clusters")
    if isinstance(digest_clusters, list):
        for entry in digest_clusters:
            if isinstance(entry, dict) and isinstance(entry.get("cluster_id"), str):
                digest_by_cluster[entry["cluster_id"]] = entry

    window = format_generation_range(
        read_generation_span(cluster_digest, "window_generations")
    )
    cards: list[str] = []
    for cluster in surface.clusters:
        input_display = (
            " + ".join(
                display_lookup.get(slug, slug.replace("_", " "))
                for slug in cluster.normalized_input_types
            )
            or "no input"
        )
        output_display = display_lookup.get(
            cluster.normalized_output_type,
            cluster.normalized_output_type.replace("_", " "),
        )
        algo_count = len(cluster.algorithm_ids)
        algo_text = f"{algo_count} ({', '.join(cluster.algorithm_ids)})"
        digest = digest_by_cluster.get(cluster.cluster_id, {})

        depth_line = (
            render_nested_position_line(cluster)
            if not cluster.reachable_from_root
            else (
                f"Depth: from_root="
                f"{render_optional_int(cluster.min_depth_from_root)}, "
                f"to_end={render_optional_int(cluster.min_depth_to_end)}"
            )
        )
        lines = [
            f"=== Cluster: {cluster.cluster_id} ===",
            f"Flow: {input_display} -> {output_display}",
            f"Algorithms: {algo_text}",
            (
                "Algorithm coverage (all gens): "
                f"{int(digest.get('algorithm_coverage_evaluated', 0))} of "
                f"{int(digest.get('algorithm_coverage_total', len(cluster.algorithm_ids)))} evaluated "
                f"({float(digest.get('algorithm_coverage_pct', 0.0)):.1f}%) | "
                f"{int(digest.get('algorithm_coverage_untested', len(cluster.algorithm_ids)))} untested"
            ),
            depth_line,
        ]
        evals = digest.get("evaluations", 0)
        failures = digest.get("failures", 0)
        # Run totals that equal the window's evidence would repeat it.
        if digest.get("run_evaluations", 0) != evals:
            lines.append(_render_run_totals_line(digest))
        if not evals:
            lines.append(f"Pipeline-conditioned evidence ({window}): 0 evaluations")
            cards.append("\n".join(lines))
            continue
        lines.append(
            f"Pipeline-conditioned evidence ({window}): {evals} evaluations | "
            f"{digest.get('successes', 0)} successes | {failures} failures"
        )
        lines.append(
            f"Aggregate fitness ({window}): "
            f"best={render_optional_metric(digest.get('best_fitness'))} | "
            f"mean={render_optional_metric(digest.get('mean_fitness'))}"
        )
        trajectory = digest.get("trajectory", ())
        lines.append(f"Recent trajectory ({window}):")
        lines.extend(render_trajectory_lines(trajectory=trajectory, max_bins=None))
        if should_render_delta_block(trajectory):
            lines.append("Raw deltas:")
            lines.extend(
                render_change_lines(
                    trajectory=trajectory,
                    delta_mean_fitness=digest.get("delta_mean_fitness"),
                    delta_best_fitness=digest.get("delta_best_fitness"),
                    delta_success_rate=digest.get("delta_success_rate"),
                )
            )

        if isinstance(failures, int) and failures > 0:
            lines.extend(_render_cluster_failure_lines(digest, scope=window))

        cards.append("\n".join(lines))

    return "\n\n".join(cards)


def _describe_semantic_type_signature(signature: SemanticTypeSignature) -> str:
    if signature.kind == "leaf":
        return _humanize_type_name(signature.name)
    if signature.kind == "seq" and signature.args:
        return f"sequence of {_describe_semantic_type_signature(signature.args[0])}"
    if signature.kind == "target" and signature.args:
        return (
            "supervised target containing "
            f"{_describe_semantic_type_signature(signature.args[0])}"
        )
    if signature.kind == "tensor":
        dimension = (
            str(signature.tensor_dimension)
            if signature.tensor_dimension is not None
            else "variable"
        )
        data_kind = (signature.tensor_data or "unspecified").lower()
        structure = (signature.tensor_structure or "unspecified").lower()
        return f"{dimension}-dimensional tensor of {data_kind} values with {structure} structure"
    return signature.name


def _describe_semantic_slug(slug: str, description_lookup: dict[str, str]) -> str:
    description = description_lookup.get(slug)
    if description is not None:
        return description
    return slug.replace("_", " ")


def _humanize_type_name(value: str) -> str:
    if "[" in value and value.endswith("]"):
        return value
    spaced = _CAMEL_WORD_RE.sub(" ", value).replace("_", " ")
    collapsed = " ".join(spaced.split())
    return collapsed.lower()


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _render_run_totals_line(digest: dict[str, object]) -> str:
    evaluations = digest.get("run_evaluations", 0)
    best = digest.get("run_best_fitness")
    best_text = (
        f"best={render_optional_metric(best)} (gen {digest.get('run_best_generation')})"
        if isinstance(best, (int, float))
        else "best=—"
    )
    return (
        f"Run totals (all gens): {evaluations} evaluations | "
        f"{digest.get('run_successes', 0)} successes | "
        f"{digest.get('run_failures', 0)} failures | {best_text}"
    )


def _render_cluster_failure_lines(
    digest: dict[str, object],
    *,
    scope: str,
) -> list[str]:
    """Render where a cluster's window failures were raised and their top message."""

    lines: list[str] = []
    attribution_text = render_failure_attribution_text(
        digest.get("failure_attribution"),
        own_label="this cluster's steps",
        self_algorithm=None,
    )
    if attribution_text is not None:
        lines.append(f"Failures ({scope}): {attribution_text}")
    message_line = render_top_failure_message_line(
        digest.get("top_failure_messages"), scope=scope
    )
    if message_line is not None:
        lines.append(message_line)
    return lines


def render_nested_position_line(cluster: ClusterDescriptor) -> str:
    """Render where a nested cluster's algorithms are sampled.

    Raises:
        HierarchicalClusterInventoryError: If the cluster records no host selector.
    """

    if not cluster.nested_selectors:
        raise HierarchicalClusterInventoryError(
            f"Nested cluster {cluster.cluster_id!r} records no host selector.",
            details={"cluster_id": cluster.cluster_id},
        )
    hosts = "; ".join(
        f"{ref.host_algorithm_id} (via {ref.selector}"
        + (f"; active only when {ref.gate}=true" if ref.gate is not None else "")
        + ")"
        for ref in cluster.nested_selectors
    )
    return f"Position: nested — sampled only as an internal component of {hosts}"
