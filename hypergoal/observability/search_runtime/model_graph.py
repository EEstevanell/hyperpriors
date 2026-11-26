"""Model explorer graph artifact builders and serializers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Mapping

from hypergoal.observability.events import JsonValue
from hypergoal.observability.search_runtime.state_models import ModelUpdateHistoryRow

MODEL_GRAPH_SCHEMA_VERSION = "model_graph"
_METRIC_VALUES: set[str] = {"empirical", "model"}
_GRAPH_MODE_VALUES: set[str] = {"overlay", "space", "explored"}


@dataclass(frozen=True, slots=True)
class ModelGraphNode:
    """One graph node in exported model graph artifacts."""

    id: str
    label: str
    kind: str
    in_degree: int
    out_degree: int

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "in_degree": int(self.in_degree),
            "out_degree": int(self.out_degree),
        }


@dataclass(frozen=True, slots=True)
class ModelGraphEdge:
    """One directed edge in exported model graph artifacts."""

    source: str
    target: str
    count: int
    probability: float
    weight_visual: float
    label: str

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "source": self.source,
            "target": self.target,
            "count": int(self.count),
            "probability": float(self.probability),
            "weight_visual": float(self.weight_visual),
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class ModelGraphArtifact:
    """Typed model graph artifact payload."""

    run_id: str
    generation: int
    graph_mode: str
    metric: str
    oriented: str
    nodes: list[ModelGraphNode]
    edges: list[ModelGraphEdge]
    summary: dict[str, JsonValue]
    schema_version: str = MODEL_GRAPH_SCHEMA_VERSION

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "generation": int(self.generation),
            "graph_mode": self.graph_mode,
            "metric": self.metric,
            "oriented": self.oriented,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "summary": _clone_json_mapping(self.summary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, JsonValue]) -> "ModelGraphArtifact":
        payload = _ensure_mapping(data, "ModelGraphArtifact")
        required = {
            "schema_version",
            "run_id",
            "generation",
            "metric",
            "oriented",
            "nodes",
            "edges",
            "summary",
        }
        missing = required - set(payload)
        if missing:
            missing_sorted = ", ".join(sorted(missing))
            raise ValueError(f"ModelGraphArtifact missing keys: {missing_sorted}.")
        schema_version = _ensure_str(payload.get("schema_version"), "schema_version")
        if schema_version != MODEL_GRAPH_SCHEMA_VERSION:
            raise ValueError(
                "schema_version must be "
                f"{MODEL_GRAPH_SCHEMA_VERSION!r} (got {schema_version!r})."
            )

        metric = _ensure_str(payload.get("metric"), "metric")
        if metric not in _METRIC_VALUES:
            raise ValueError(
                "metric must be one of empirical|model " f"(got {metric!r})."
            )
        graph_mode = (
            _ensure_str(payload.get("graph_mode"), "graph_mode")
            if "graph_mode" in payload
            else "explored"
        )
        if graph_mode not in _GRAPH_MODE_VALUES:
            raise ValueError(
                "graph_mode must be one of overlay|space|explored "
                f"(got {graph_mode!r})."
            )

        nodes_raw = payload.get("nodes")
        if not isinstance(nodes_raw, list):
            raise ValueError("nodes must be a list.")
        nodes: list[ModelGraphNode] = []
        for raw in nodes_raw:
            row = _ensure_mapping(raw, "node")
            nodes.append(
                ModelGraphNode(
                    id=_ensure_str(row.get("id"), "node.id"),
                    label=_ensure_str(row.get("label"), "node.label"),
                    kind=_ensure_str(row.get("kind"), "node.kind"),
                    in_degree=_ensure_int(row.get("in_degree"), "node.in_degree"),
                    out_degree=_ensure_int(row.get("out_degree"), "node.out_degree"),
                )
            )

        edges_raw = payload.get("edges")
        if not isinstance(edges_raw, list):
            raise ValueError("edges must be a list.")
        edges: list[ModelGraphEdge] = []
        for raw in edges_raw:
            row = _ensure_mapping(raw, "edge")
            edges.append(
                ModelGraphEdge(
                    source=_ensure_str(row.get("source"), "edge.source"),
                    target=_ensure_str(row.get("target"), "edge.target"),
                    count=_ensure_int(row.get("count"), "edge.count"),
                    probability=_ensure_float(
                        row.get("probability"), "edge.probability"
                    ),
                    weight_visual=_ensure_float(
                        row.get("weight_visual"), "edge.weight_visual"
                    ),
                    label=_ensure_str(row.get("label"), "edge.label"),
                )
            )
        summary = _ensure_json_mapping(payload.get("summary"), "summary")
        return cls(
            schema_version=schema_version,
            run_id=_ensure_str(payload.get("run_id"), "run_id"),
            generation=_ensure_int(payload.get("generation"), "generation"),
            graph_mode=graph_mode,
            metric=metric,
            oriented=_ensure_str(payload.get("oriented"), "oriented"),
            nodes=nodes,
            edges=edges,
            summary=summary,
        )


def load_model_graph_artifact(path: Path) -> ModelGraphArtifact:
    """Load one typed model graph artifact from JSON file."""

    if not path.exists():
        raise FileNotFoundError(f"Model graph artifact not found: {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ModelGraphArtifact.from_dict(_ensure_mapping(payload, "ModelGraphArtifact"))


def build_model_graph_artifact(
    *,
    run_id: str,
    generation: int,
    graph_mode: str,
    metric: str,
    model_update_history: list[ModelUpdateHistoryRow],
    sampled_pipeline_json_by_hash: Mapping[str, dict[str, JsonValue]],
    search_space_nodes: list[dict[str, JsonValue]] | None,
    search_space_edges: list[dict[str, JsonValue]] | None,
    top_k: int | None,
    min_p: float | None,
) -> ModelGraphArtifact:
    """Build a deterministic graph artifact for one generation."""

    mode_requested = graph_mode.strip().lower()
    if mode_requested not in _GRAPH_MODE_VALUES:
        raise ValueError(
            "graph_mode must be one of overlay|space|explored "
            f"(got {mode_requested!r})."
        )
    metric_requested = metric.strip().lower()
    if metric_requested not in _METRIC_VALUES:
        raise ValueError(
            f"metric must be one of empirical|model (got {metric_requested!r})."
        )

    explored_rows = [
        row for row in model_update_history if int(row.generation) == int(generation)
    ]
    explored_counts, explored_labels, explored_meta = _build_explored_edges(
        update_rows=explored_rows,
        sampled_pipeline_json_by_hash=sampled_pipeline_json_by_hash,
    )

    space_counts, space_labels, space_node_kinds = _build_space_edges(
        nodes=search_space_nodes,
        edges=search_space_edges,
    )

    mode_effective = mode_requested
    mode_fallback_reason: str | None = None
    if mode_requested in {"space", "overlay"} and not space_counts:
        mode_effective = "explored"
        mode_fallback_reason = (
            "search-space graph unavailable; falling back to explored"
        )

    if mode_effective == "explored":
        selected_edges = _edges_from_explored_counts(explored_counts)
    elif mode_effective == "space":
        selected_edges = _edges_from_space_counts(space_counts)
    else:
        selected_edges = _edges_from_overlay(
            space_counts=space_counts,
            explored_counts=explored_counts,
        )

    filtered_edges = _filter_edges(selected_edges, top_k=top_k, min_p=min_p)
    if not filtered_edges:
        raise ValueError(
            "Graph filters removed all edges. Lower min_p/top_k or disable filtering."
        )

    node_labels: dict[str, str] = {}
    node_labels.update(space_labels)
    node_labels.update(explored_labels)

    in_degree: dict[str, int] = {}
    out_degree: dict[str, int] = {}
    for edge in filtered_edges:
        out_degree[edge.source] = out_degree.get(edge.source, 0) + 1
        in_degree[edge.target] = in_degree.get(edge.target, 0) + 1

    node_ids = sorted(
        set(in_degree) | set(out_degree) | {"Start", "End"},
        key=lambda value: (_node_kind(value), value),
    )
    nodes = [
        ModelGraphNode(
            id=node_id,
            label=node_labels.get(node_id, _default_node_label(node_id)),
            kind=space_node_kinds.get(node_id, _node_kind(node_id)),
            in_degree=int(in_degree.get(node_id, 0)),
            out_degree=int(out_degree.get(node_id, 0)),
        )
        for node_id in node_ids
    ]

    explored_nodes = _nodes_from_edge_counts(explored_counts)
    space_nodes = _nodes_from_edge_counts(space_counts)
    coverage_edge_ratio = (
        (len(explored_counts) / float(len(space_counts))) if space_counts else None
    )
    coverage_node_ratio = (
        (len(explored_nodes) / float(len(space_nodes))) if space_nodes else None
    )

    top_edges = [
        {
            "source": edge.source,
            "target": edge.target,
            "probability": float(edge.probability),
            "count": int(edge.count),
        }
        for edge in sorted(
            filtered_edges,
            key=lambda item: (
                -float(item.probability),
                -int(item.count),
                item.source,
                item.target,
            ),
        )[:12]
    ]

    summary: dict[str, JsonValue] = {
        "graph_mode_requested": mode_requested,
        "graph_mode_effective": mode_effective,
        "metric_requested": metric_requested,
        "metric_effective": "empirical",
        "orientation": "LR",
        "updates_total": int(explored_meta["updates_total"]),
        "evaluations_total": int(explored_meta["evaluations_total"]),
        "evaluations_with_structure": int(explored_meta["evaluations_with_structure"]),
        "evaluations_missing_structure": int(
            explored_meta["evaluations_missing_structure"]
        ),
        "space_nodes_total": int(len(space_nodes)),
        "space_edges_total": int(len(space_counts)),
        "explored_nodes_total": int(len(explored_nodes)),
        "explored_edges_total": int(len(explored_counts)),
        "coverage_edge_ratio": coverage_edge_ratio,
        "coverage_node_ratio": coverage_node_ratio,
        "nodes_total": int(len(nodes)),
        "edges_total": int(len(filtered_edges)),
        "filters": {
            "top_k": None if top_k is None else int(top_k),
            "min_p": None if min_p is None else float(min_p),
        },
        "top_edges": top_edges,
    }
    if metric_requested == "model":
        summary["metric_fallback_reason"] = (
            "model transition probabilities unavailable; using empirical transitions"
        )
    if mode_fallback_reason is not None:
        summary["mode_fallback_reason"] = mode_fallback_reason

    return ModelGraphArtifact(
        run_id=run_id,
        generation=int(generation),
        graph_mode=mode_effective,
        metric="empirical",
        oriented="LR",
        nodes=nodes,
        edges=filtered_edges,
        summary=summary,
    )


def render_model_graph_dot(artifact: ModelGraphArtifact) -> str:
    """Render DOT source for a model graph artifact."""

    lines = [
        "digraph ModelGraph {",
        "  rankdir=LR;",
        "  graph [splines=true, overlap=false, pad=0.2];",
        '  node [shape=box, style="rounded,filled", fillcolor="#f8fafc", color="#1f2937", fontname="Menlo"];',
        '  edge [color="#334155", fontname="Menlo", fontsize=10];',
    ]

    for node in artifact.nodes:
        shape = "box"
        fillcolor = "#f8fafc"
        if node.kind == "start":
            shape = "circle"
            fillcolor = "#dcfce7"
        elif node.kind == "end":
            shape = "doublecircle"
            fillcolor = "#fee2e2"
        lines.append(
            "  "
            + _dot_quote(node.id)
            + " [label="
            + _dot_quote(node.label)
            + f', shape={shape}, fillcolor="{fillcolor}"];'
        )

    for edge in artifact.edges:
        lines.append(
            "  "
            + _dot_quote(edge.source)
            + " -> "
            + _dot_quote(edge.target)
            + " [label="
            + _dot_quote(edge.label)
            + f", penwidth={edge.weight_visual:.3f}];"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def build_model_graph_filenames(*, generation: int, graph_mode: str) -> dict[str, str]:
    """Return deterministic model graph artifact filenames."""

    mode = graph_mode.strip().lower()
    if mode not in _GRAPH_MODE_VALUES:
        raise ValueError(
            "graph_mode must be one of overlay|space|explored " f"(got {graph_mode!r})."
        )
    suffix = f"model_graph.{mode}.g{int(generation)}"
    return {
        "json": f"{suffix}.json",
        "dot": f"{suffix}.dot",
        "svg": f"{suffix}.svg",
    }


def render_dot_to_svg(*, dot_path: Path, svg_path: Path) -> str | None:
    """Render DOT file to SVG using graphviz `dot` binary.

    Returns:
        `None` when rendering succeeds, otherwise an error string.
    """

    try:
        completed = subprocess.run(
            ["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return "graphviz 'dot' binary not found"
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        if not stderr:
            stderr = f"dot exited with code {completed.returncode}"
        return stderr
    return None


def _build_explored_edges(
    *,
    update_rows: list[ModelUpdateHistoryRow],
    sampled_pipeline_json_by_hash: Mapping[str, dict[str, JsonValue]],
) -> tuple[
    dict[tuple[str, str], int],
    dict[str, str],
    dict[str, int],
]:
    pairs: set[tuple[str, str]] = set()
    for row in update_rows:
        if row.evaluation_id and row.pipeline_hash:
            pairs.add((str(row.evaluation_id), str(row.pipeline_hash)))
        pairs.update(row.contributors)
    eval_pairs = sorted(pairs)

    edge_counts: dict[tuple[str, str], int] = {}
    node_labels: dict[str, str] = {}
    evaluations_with_structure = 0
    evaluations_missing_structure = 0

    for _, pipeline_hash in eval_pairs:
        payload = sampled_pipeline_json_by_hash.get(pipeline_hash)
        if not isinstance(payload, dict):
            evaluations_missing_structure += 1
            continue
        sequence = _extract_pipeline_sequence(payload)
        if not sequence:
            evaluations_missing_structure += 1
            continue
        evaluations_with_structure += 1
        _accumulate_sequence_edges(
            sequence=sequence,
            edge_counts=edge_counts,
            node_labels=node_labels,
        )

    metadata = {
        "updates_total": int(len(update_rows)),
        "evaluations_total": int(len(eval_pairs)),
        "evaluations_with_structure": int(evaluations_with_structure),
        "evaluations_missing_structure": int(evaluations_missing_structure),
    }
    return edge_counts, node_labels, metadata


def _build_space_edges(
    *,
    nodes: list[dict[str, JsonValue]] | None,
    edges: list[dict[str, JsonValue]] | None,
) -> tuple[
    dict[tuple[str, str], int],
    dict[str, str],
    dict[str, str],
]:
    node_labels: dict[str, str] = {}
    node_kinds: dict[str, str] = {}
    if isinstance(nodes, list):
        for raw in nodes:
            if not isinstance(raw, dict):
                continue
            node_id = raw.get("id")
            if not isinstance(node_id, str) or not node_id:
                continue
            label = raw.get("label")
            node_labels[node_id] = (
                str(label)
                if isinstance(label, str) and label
                else _default_node_label(node_id)
            )
            kind = raw.get("kind")
            node_kinds[node_id] = (
                str(kind) if isinstance(kind, str) and kind else _node_kind(node_id)
            )

    edge_counts: dict[tuple[str, str], int] = {}
    if isinstance(edges, list):
        for raw in edges:
            if not isinstance(raw, dict):
                continue
            source = raw.get("source")
            target = raw.get("target")
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            multiplicity = raw.get("multiplicity")
            count = (
                int(multiplicity)
                if isinstance(multiplicity, int) and multiplicity > 0
                else 1
            )
            key = (source, target)
            edge_counts[key] = edge_counts.get(key, 0) + count
            node_labels.setdefault(source, _default_node_label(source))
            node_labels.setdefault(target, _default_node_label(target))
            node_kinds.setdefault(source, _node_kind(source))
            node_kinds.setdefault(target, _node_kind(target))

    return edge_counts, node_labels, node_kinds


def _edges_from_explored_counts(
    edge_counts: dict[tuple[str, str], int],
) -> list[ModelGraphEdge]:
    outgoing_totals: dict[str, int] = {}
    for (source, _target), count in edge_counts.items():
        outgoing_totals[source] = outgoing_totals.get(source, 0) + int(count)

    out: list[ModelGraphEdge] = []
    for (source, target), count in sorted(edge_counts.items()):
        total = int(outgoing_totals.get(source, 0))
        probability = (float(count) / float(total)) if total > 0 else 0.0
        out.append(
            ModelGraphEdge(
                source=source,
                target=target,
                count=int(count),
                probability=float(probability),
                weight_visual=1.0 + (4.0 * float(probability)),
                label=f"{probability:.3f} ({int(count)})",
            )
        )
    return out


def _edges_from_space_counts(
    edge_counts: dict[tuple[str, str], int],
) -> list[ModelGraphEdge]:
    outgoing_degree: dict[str, int] = {}
    for source, _target in edge_counts:
        outgoing_degree[source] = outgoing_degree.get(source, 0) + 1

    out: list[ModelGraphEdge] = []
    for (source, target), count in sorted(edge_counts.items()):
        degree = int(outgoing_degree.get(source, 0))
        probability = (1.0 / float(degree)) if degree > 0 else 0.0
        out.append(
            ModelGraphEdge(
                source=source,
                target=target,
                count=int(count),
                probability=float(probability),
                weight_visual=1.0 + (2.0 * float(probability)),
                label=f"space ({int(count)})",
            )
        )
    return out


def _edges_from_overlay(
    *,
    space_counts: dict[tuple[str, str], int],
    explored_counts: dict[tuple[str, str], int],
) -> list[ModelGraphEdge]:
    edges: dict[tuple[str, str], ModelGraphEdge] = {}

    for edge in _edges_from_space_counts(space_counts):
        key = (edge.source, edge.target)
        edges[key] = ModelGraphEdge(
            source=edge.source,
            target=edge.target,
            count=edge.count,
            probability=0.0,
            weight_visual=1.0,
            label="space",
        )

    for edge in _edges_from_explored_counts(explored_counts):
        key = (edge.source, edge.target)
        edges[key] = ModelGraphEdge(
            source=edge.source,
            target=edge.target,
            count=edge.count,
            probability=edge.probability,
            weight_visual=edge.weight_visual,
            label=edge.label,
        )

    return [edges[key] for key in sorted(edges)]


def _extract_pipeline_sequence(
    pipeline_json: Mapping[str, JsonValue],
) -> list[tuple[str, str]]:
    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, list):
        return []

    sequence: list[tuple[str, str]] = []
    for raw in algorithms:
        if not isinstance(raw, dict):
            continue
        name = raw.get("name")
        module = raw.get("module")
        if not isinstance(name, str) or not name:
            continue
        if isinstance(module, str) and module:
            node_id = f"{module}.{name}"
        else:
            node_id = name
        sequence.append((node_id, name))
    return sequence


def _accumulate_sequence_edges(
    *,
    sequence: list[tuple[str, str]],
    edge_counts: dict[tuple[str, str], int],
    node_labels: dict[str, str],
) -> None:
    chain = [("Start", "Start"), *sequence, ("End", "End")]
    for node_id, label in chain:
        node_labels.setdefault(node_id, label)
    for idx in range(len(chain) - 1):
        source = chain[idx][0]
        target = chain[idx + 1][0]
        key = (source, target)
        edge_counts[key] = edge_counts.get(key, 0) + 1


def _filter_edges(
    edges: list[ModelGraphEdge],
    *,
    top_k: int | None,
    min_p: float | None,
) -> list[ModelGraphEdge]:
    filtered = list(edges)
    if min_p is not None:
        filtered = [
            edge for edge in filtered if float(edge.probability) >= float(min_p)
        ]
    if top_k is None:
        return filtered

    by_source: dict[str, list[ModelGraphEdge]] = {}
    for edge in filtered:
        by_source.setdefault(edge.source, []).append(edge)

    kept: list[ModelGraphEdge] = []
    for source in sorted(by_source):
        ranked = sorted(
            by_source[source],
            key=lambda item: (
                -float(item.probability),
                -int(item.count),
                item.target,
            ),
        )
        kept.extend(ranked[: int(top_k)])
    kept.sort(key=lambda item: (item.source, item.target))
    return kept


def _nodes_from_edge_counts(edge_counts: dict[tuple[str, str], int]) -> set[str]:
    values: set[str] = set()
    for source, target in edge_counts:
        values.add(source)
        values.add(target)
    return values


def _node_kind(node_id: str) -> str:
    if node_id == "Start":
        return "start"
    if node_id == "End":
        return "end"
    return "model"


def _default_node_label(node_id: str) -> str:
    if node_id in {"Start", "End"}:
        return node_id
    return node_id.rsplit(".", 1)[-1]


def _dot_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _clone_json_mapping(value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"mapping keys must be strings (got {key!r}).")
        out[key] = item
    return out


def _ensure_mapping(value: object, name: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    out: dict[str, JsonValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings.")
        out[key] = item
    return out


def _ensure_json_mapping(value: object, name: str) -> dict[str, JsonValue]:
    mapping = _ensure_mapping(value, name)
    return {str(key): item for key, item in mapping.items()}


def _ensure_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _ensure_int(value: object, name: str) -> int:
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return int(value)


def _ensure_float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")
    return float(value)
