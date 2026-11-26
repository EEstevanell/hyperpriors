from __future__ import annotations

import json
from pathlib import Path

from hypergoal.observability.search_runtime.model_graph import (
    ModelGraphArtifact,
    build_model_graph_artifact,
    load_model_graph_artifact,
    render_model_graph_dot,
)
from hypergoal.observability.search_runtime.state_models import ModelUpdateHistoryRow


def _row(
    *,
    generation: int,
    evaluation_id: str,
    pipeline_hash: str,
) -> ModelUpdateHistoryRow:
    return ModelUpdateHistoryRow(
        generation=generation,
        evaluation_id=evaluation_id,
        evaluation_seq=1,
        pipeline_hash=pipeline_hash,
        source="base",
        reward=1.0,
        method="categorical",
        target="TGT",
        abs_delta=0.2,
        signed_delta=0.2,
        before={"chosen_probability": 0.5},
        after={"chosen_probability": 0.7},
        delta={"abs_delta": 0.2, "signed_delta": 0.2},
    )


def test_build_model_graph_artifact_computes_probabilities() -> None:
    artifact = build_model_graph_artifact(
        run_id="run",
        generation=0,
        graph_mode="explored",
        metric="empirical",
        model_update_history=[
            _row(generation=0, evaluation_id="e1", pipeline_hash="h1"),
            _row(generation=0, evaluation_id="e2", pipeline_hash="h1"),
            _row(generation=0, evaluation_id="e3", pipeline_hash="h2"),
        ],
        sampled_pipeline_json_by_hash={
            "h1": {
                "algorithms": [
                    {"name": "Identity", "module": "m"},
                    {"name": "PCA", "module": "m"},
                ]
            },
            "h2": {
                "algorithms": [
                    {"name": "Identity", "module": "m"},
                    {"name": "SVC", "module": "m"},
                ]
            },
        },
        search_space_nodes=None,
        search_space_edges=None,
        top_k=None,
        min_p=None,
    )

    edges = {(edge.source, edge.target): edge for edge in artifact.edges}
    assert artifact.graph_mode == "explored"
    assert ("Start", "m.Identity") in edges
    assert edges[("Start", "m.Identity")].probability == 1.0
    assert edges[("m.Identity", "m.PCA")].probability == 2.0 / 3.0
    assert edges[("m.Identity", "m.SVC")].probability == 1.0 / 3.0


def test_render_model_graph_dot_is_lr_oriented() -> None:
    artifact = ModelGraphArtifact(
        run_id="run",
        generation=0,
        graph_mode="explored",
        metric="empirical",
        oriented="LR",
        nodes=[],
        edges=[],
        summary={},
    )
    dot = render_model_graph_dot(artifact)
    assert "rankdir=LR;" in dot


def test_load_model_graph_artifact_roundtrip(tmp_path: Path) -> None:
    artifact = ModelGraphArtifact(
        run_id="run",
        generation=1,
        graph_mode="explored",
        metric="empirical",
        oriented="LR",
        nodes=[],
        edges=[],
        summary={"nodes_total": 0},
    )
    path = tmp_path / "model_graph.explored.g1.json"
    path.write_text(json.dumps(artifact.to_dict()), encoding="utf-8")

    loaded = load_model_graph_artifact(path)

    assert loaded.run_id == "run"
    assert loaded.generation == 1
    assert loaded.graph_mode == "explored"
    assert loaded.summary["nodes_total"] == 0
