"""Helpers for serializing search-space graph payloads."""

from __future__ import annotations

from hypergoal.observability.events import JsonValue


def extract_search_space_graph_payload(
    state: object,
) -> tuple[list[dict[str, JsonValue]], list[dict[str, JsonValue]]]:
    """Extract graph nodes/edges from search state when available."""

    graph = getattr(state, "graph", None)
    if graph is None:
        return [], []

    nodes_fn = getattr(graph, "nodes", None)
    succ_fn = getattr(graph, "successors", None)
    if not callable(nodes_fn) or not callable(succ_fn):
        return [], []

    edge_counts: dict[tuple[str, str], int] = {}
    labels: dict[str, str] = {}
    kinds: dict[str, str] = {}
    try:
        all_nodes = list(nodes_fn())
        for raw in all_nodes:
            node_id, label, kind = collapse_prefix_graph_node(raw)
            labels.setdefault(node_id, label)
            kinds.setdefault(node_id, kind)
        for source_raw in all_nodes:
            source_id, source_label, source_kind = collapse_prefix_graph_node(
                source_raw
            )
            labels.setdefault(source_id, source_label)
            kinds.setdefault(source_id, source_kind)
            for target_raw in succ_fn(source_raw):
                target_id, target_label, target_kind = collapse_prefix_graph_node(
                    target_raw
                )
                labels.setdefault(target_id, target_label)
                kinds.setdefault(target_id, target_kind)
                key = (source_id, target_id)
                edge_counts[key] = edge_counts.get(key, 0) + 1
    except BaseException:
        return [], []

    node_ids = sorted(
        labels, key=lambda value: (graph_kind_rank(kinds.get(value)), value)
    )
    nodes: list[dict[str, JsonValue]] = [
        {
            "id": node_id,
            "label": labels[node_id],
            "kind": kinds.get(node_id, "model"),
        }
        for node_id in node_ids
    ]
    edges: list[dict[str, JsonValue]] = [
        {
            "source": source,
            "target": target,
            "multiplicity": int(count),
        }
        for (source, target), count in sorted(edge_counts.items())
    ]
    return nodes, edges


def collapse_prefix_graph_node(node: object) -> tuple[str, str, str]:
    """Collapse a PrefixGraph node to stable id/label/kind tuples."""

    try:
        from hypergoal.core.grammar.prefix_graph import EndNode, PrefixNode, StartNode
    except BaseException:
        return str(node), str(node), "model"

    if isinstance(node, StartNode):
        return "Start", "Start", "start"
    if isinstance(node, EndNode):
        return "End", "End", "end"
    if isinstance(node, PrefixNode):
        algorithm = node.last_algorithm
        node_id = f"{algorithm.__module__}.{algorithm.__qualname__}"
        return node_id, algorithm.__name__, "model"
    raw = str(node)
    if raw == "Start":
        return "Start", "Start", "start"
    if raw == "End":
        return "End", "End", "end"
    return raw, raw, "model"


def graph_kind_rank(kind: str | None) -> int:
    """Order graph kinds for deterministic node ordering."""

    if kind == "start":
        return 0
    if kind == "end":
        return 2
    return 1
