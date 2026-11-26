from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hypergoal.optimization.evidence.store import EvidenceStore
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence


def _make_evidence(gen: int, idx: int) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=f"eval-{gen}-{idx}",
        generation=gen,
        evaluation_seq=(gen * 10) + idx + 1,
        pipeline_repr=f"Pipeline({idx})",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Pipeline",
                    "module": "hypergoal.tests.optimization.evidence.test_evidence_store",
                    "params": {"idx": idx},
                }
            ]
        },
        pipeline_hash=f"hash-{gen}-{idx}",
        source="base" if idx % 2 == 0 else "effective",
        sampler_trace={
            "0000.method": "choice",
            "0000.handle": "model",
            "0000.value": idx,
        },
        status="SUCCESS",
        fitness=(1.0 - idx * 0.1,),
        observations={"training_time_ms": 10.0 + idx},
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        telemetry_ref=None,
        telemetry_summary={},
        custom={},
    )


def test_persist_and_load_generation(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    gen = Generation(number=0, evidence=(_make_evidence(0, 0), _make_evidence(0, 1)))
    store.persist(gen)

    loaded = store.load(0)
    assert loaded == gen


def test_load_missing_generation_returns_none(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    assert store.load(42) is None


def test_load_all_orders_by_generation_number(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    gen1 = Generation(number=1, evidence=(_make_evidence(1, 0),))
    gen0 = Generation(number=0, evidence=(_make_evidence(0, 0),))
    store.persist(gen1)
    store.persist(gen0)

    loaded = store.load_all()
    assert loaded == [gen0, gen1]


def test_jsonl_preserves_evidence_order(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    evidence = (_make_evidence(0, 0), _make_evidence(0, 1))
    gen = Generation(number=0, evidence=evidence)
    store.persist(gen)

    gen_file = tmp_path / "gen_0000.jsonl"
    lines = [json.loads(line) for line in gen_file.read_text().splitlines()]
    assert [item["evaluation_id"] for item in lines] == [
        evidence[0].evaluation_id,
        evidence[1].evaluation_id,
    ]


def test_load_all_skips_unexpected_gen_files(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    gen0 = Generation(number=0, evidence=(_make_evidence(0, 0),))
    store.persist(gen0)
    (tmp_path / "gen_backup.jsonl").write_text("not a generation", encoding="utf-8")

    loaded = store.load_all()
    assert loaded == [gen0]


def test_persist_allows_nan_and_inf(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path)
    evidence = PipelineEvidence(
        run_id="run-1",
        evaluation_id="eval-1",
        generation=0,
        evaluation_seq=1,
        pipeline_repr="Pipeline()",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Pipeline",
                    "module": "hypergoal.tests.optimization.evidence.test_evidence_store",
                    "params": {},
                }
            ]
        },
        pipeline_hash="hash",
        source="base",
        sampler_trace={
            "0000.method": "choice",
            "0000.handle": "model",
            "0000.value": 1,
        },
        status="SUCCESS",
        fitness=(float("nan"), float("inf")),
        observations={"loss": float("nan"), "score": float("inf")},
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        telemetry_ref=None,
        telemetry_summary={},
        custom={},
    )
    gen = Generation(number=0, evidence=(evidence,))
    store.persist(gen)

    loaded = store.load(0)
    assert loaded is not None
    assert loaded.evidence[0].fitness is not None
    assert len(loaded.evidence[0].fitness) == 2


def test_open_uses_run_root_when_provided(tmp_path: Path) -> None:
    run_root = tmp_path / "run_root"
    store = EvidenceStore.open("run-1", run_root=run_root)
    assert store.evidence_root == run_root / "evidence"


def test_open_uses_base_path_when_run_root_missing(tmp_path: Path) -> None:
    base_path = tmp_path / "base"
    store = EvidenceStore.open("run-1", base_path=base_path)
    assert store.evidence_root == base_path / "run-1" / "evidence"


def test_open_requires_run_root_or_base_path() -> None:
    with pytest.raises(ValueError, match="run_root or base_path"):
        EvidenceStore.open("run-1")


def test_init_requires_evidence_root() -> None:
    with pytest.raises(ValueError, match="evidence_root"):
        EvidenceStore(None)  # type: ignore[arg-type]
