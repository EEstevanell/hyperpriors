from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from hypergoal.api.automl import SearchRun
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence
from hypergoal.types import Vector


class ScaleVector(AlgorithmBase):
    def __init__(self, factor: float = 1.0) -> None:
        self.factor = float(factor)

    def run(self, x: Vector) -> Vector:
        return [float(value) * self.factor for value in cast(Sequence[float], x)]


def _build_run(
    tmp_path: Path,
    *,
    objective_names: list[str],
    maximize: list[bool],
) -> SearchRun:
    run_root = tmp_path / "run"
    evidence_root = run_root / "evidence"
    artifacts_root = run_root / "artifacts"
    meta_root = run_root / "meta"
    evidence_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    search_space_metadata_path = meta_root / "search_space.json"
    search_space_metadata_path.write_text("{}", encoding="utf-8")

    run_config_metadata = {
        "objective_names": objective_names,
        "maximize": maximize,
    }
    run_config_metadata_path = meta_root / "run_config.json"
    run_config_metadata_path.write_text(
        json.dumps(run_config_metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    search_summary_path = meta_root / "search_summary.json"

    return SearchRun(
        run_id="run-1",
        run_root=run_root,
        evidence_root=evidence_root,
        artifacts_root=artifacts_root,
        results=[],
        search_space_metadata={},
        search_space_metadata_path=search_space_metadata_path,
        run_config_metadata=run_config_metadata,
        run_config_metadata_path=run_config_metadata_path,
        success=True,
        termination_reason="max_generations_reached",
        error_message=None,
        search_summary_path=search_summary_path,
        input_types=(Vector,),
        output_type=Vector,
    )


def _make_success_evidence(
    *,
    generation: int,
    evaluation_id: str,
    fitness: tuple[float, ...],
    pipeline_hash: str,
    factor: float,
    source: str = "base",
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        evaluation_seq=(generation * 100) + 1,
        pipeline_repr=f"ScaleVector(factor={factor})",
        pipeline_json={
            "algorithms": [
                {
                    "name": ScaleVector.__qualname__,
                    "module": ScaleVector.__module__,
                    "params": {"factor": factor},
                }
            ]
        },
        pipeline_hash=pipeline_hash,
        source=source,
        sampler_trace={
            "0000.method": "choice",
            "0000.handle": "pipeline",
            "0000.value": pipeline_hash,
        },
        status="SUCCESS",
        fitness=fitness,
        observations={},
        telemetry_ref=None,
        telemetry_summary={},
        custom={},
    )


def _persist_by_generation(
    run: SearchRun, evidences: Sequence[PipelineEvidence]
) -> None:
    grouped: dict[int, list[PipelineEvidence]] = {}
    for evidence in evidences:
        grouped.setdefault(int(evidence.generation), []).append(evidence)

    store = EvidenceStore(run.evidence_root)
    for generation in sorted(grouped):
        store.persist(
            Generation(number=generation, evidence=tuple(grouped[generation]))
        )


def test_search_run_best_and_top_k_are_manifest_backed(tmp_path: Path) -> None:
    run = _build_run(
        tmp_path=tmp_path / "inference_best_topk",
        objective_names=["f1_macro"],
        maximize=[True],
    )
    evidences = [
        _make_success_evidence(
            generation=0,
            evaluation_id="eval-a",
            fitness=(0.9,),
            pipeline_hash="hash-a",
            factor=1.0,
        ),
        _make_success_evidence(
            generation=0,
            evaluation_id="eval-c",
            fitness=(0.9,),
            pipeline_hash="hash-c",
            factor=1.0,
        ),
        _make_success_evidence(
            generation=1,
            evaluation_id="eval-b",
            fitness=(0.9,),
            pipeline_hash="hash-b",
            factor=1.0,
        ),
        _make_success_evidence(
            generation=2,
            evaluation_id="eval-d",
            fitness=(0.8,),
            pipeline_hash="hash-d",
            factor=1.0,
        ),
    ]
    _persist_by_generation(run, evidences)

    assert run.results == []

    best = run.best()
    assert best.pipeline_hash == "hash-a"

    top_three = run.top_k(3)
    assert [candidate.pipeline_hash for candidate in top_three] == [
        "hash-a",
        "hash-c",
        "hash-b",
    ]


def test_search_run_top_k_respects_minimize_objectives(tmp_path: Path) -> None:
    run = _build_run(
        tmp_path=tmp_path / "inference_minimize",
        objective_names=["mse"],
        maximize=[False],
    )
    _persist_by_generation(
        run,
        [
            _make_success_evidence(
                generation=0,
                evaluation_id="eval-1",
                fitness=(0.2,),
                pipeline_hash="hash-1",
                factor=1.0,
            ),
            _make_success_evidence(
                generation=0,
                evaluation_id="eval-2",
                fitness=(0.1,),
                pipeline_hash="hash-2",
                factor=1.0,
            ),
        ],
    )

    assert run.best().pipeline_hash == "hash-2"


def test_search_run_pareto_front_returns_requested_front(tmp_path: Path) -> None:
    run = _build_run(
        tmp_path=tmp_path / "inference_pareto",
        objective_names=["obj_a", "obj_b"],
        maximize=[True, True],
    )
    _persist_by_generation(
        run,
        [
            _make_success_evidence(
                generation=1,
                evaluation_id="eval-b",
                fitness=(0.9, 0.1),
                pipeline_hash="hash-b",
                factor=1.0,
            ),
            _make_success_evidence(
                generation=0,
                evaluation_id="eval-a",
                fitness=(0.8, 0.8),
                pipeline_hash="hash-a",
                factor=1.0,
            ),
            _make_success_evidence(
                generation=2,
                evaluation_id="eval-c",
                fitness=(0.1, 0.9),
                pipeline_hash="hash-c",
                factor=1.0,
            ),
            _make_success_evidence(
                generation=3,
                evaluation_id="eval-d",
                fitness=(0.2, 0.2),
                pipeline_hash="hash-d",
                factor=1.0,
            ),
        ],
    )

    front_one = run.pareto(front=1)
    assert {candidate.pipeline_hash for candidate in front_one} == {
        "hash-a",
        "hash-b",
        "hash-c",
    }
    assert [candidate.pipeline_hash for candidate in front_one[:2]] == [
        "hash-b",
        "hash-c",
    ]

    front_two = run.pareto(front=2)
    assert [candidate.pipeline_hash for candidate in front_two] == ["hash-d"]


def test_refit_best_predict_and_score_use_default_objective_metrics(
    tmp_path: Path,
) -> None:
    run = _build_run(
        tmp_path=tmp_path / "inference_refit",
        objective_names=["accuracy"],
        maximize=[True],
    )
    _persist_by_generation(
        run,
        [
            _make_success_evidence(
                generation=0,
                evaluation_id="eval-1",
                fitness=(0.9,),
                pipeline_hash="hash-1",
                factor=1.0,
            )
        ],
    )

    trained = run.refit_best(X=[0.0, 1.0, 1.0], y=[0.0, 1.0, 1.0])
    predictions = trained.predict(X=[0.0, 1.0])
    assert list(cast(Sequence[float], predictions)) == [0.0, 1.0]

    scores = trained.score(X=[0.0, 1.0], y=[0.0, 1.0])
    assert scores["accuracy"] == pytest.approx(1.0)

    evaluated = run.best().evaluate(
        X_train=[0.0, 1.0],
        y_train=[0.0, 1.0],
        X_test=[0.0, 1.0],
        y_test=[0.0, 1.0],
    )
    assert evaluated["accuracy"] == pytest.approx(1.0)

    refit_top = run.refit_top_k(1, X=[0.0, 1.0], y=[0.0, 1.0])
    assert len(refit_top) == 1


def test_search_run_raises_explicit_validation_errors(tmp_path: Path) -> None:
    run = _build_run(
        tmp_path=tmp_path,
        objective_names=["f1_macro"],
        maximize=[True],
    )
    _persist_by_generation(
        run,
        [
            _make_success_evidence(
                generation=0,
                evaluation_id="eval-1",
                fitness=(0.9,),
                pipeline_hash="hash-1",
                factor=1.0,
            )
        ],
    )

    with pytest.raises(ValueError, match="k must be"):
        run.top_k(0)
    with pytest.raises(ValueError, match="front must be"):
        run.pareto(front=0)
    with pytest.raises(ValueError, match="between 1 and"):
        run.pareto(front=2)
