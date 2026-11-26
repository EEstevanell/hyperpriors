from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from hypergoal.optimization.evidence.serialization import (
    generation_from_dict,
    generation_to_dict,
    pipeline_evidence_from_dict,
    pipeline_evidence_to_dict,
)
from hypergoal.optimization.evidence.types import Generation, PipelineEvidence


def _sample_evidence(*, status: str = "SUCCESS") -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id="eval-1",
        generation=0,
        evaluation_seq=3,
        pipeline_repr="Pipeline()",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Pipeline",
                    "module": "hypergoal.tests.optimization.evidence.test_evidence_roundtrip",
                    "params": {"status": status},
                }
            ]
        },
        pipeline_hash="abc123",
        source="base",
        sampler_trace={
            "0000.method": "choice",
            "0000.handle": "model",
            "0000.value": 1,
        },
        status=status,
        fitness=(0.5, 1.0),
        observations={"training_time_ms": 12.5, "peak_memory_bytes": 1024},
        error_type=None,
        error_message=None,
        error_traceback=None,
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        telemetry_ref={"backend": "wandb"},
        telemetry_summary={"best_val": 0.5},
        custom={"fold": 1},
    )


def test_pipeline_evidence_roundtrip() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    recovered = pipeline_evidence_from_dict(payload)
    assert recovered == evidence


def test_pipeline_evidence_roundtrip_accepts_epsilon_source() -> None:
    evidence = _sample_evidence()
    evidence = replace(evidence, source="epsilon")

    payload = pipeline_evidence_to_dict(evidence)
    recovered = pipeline_evidence_from_dict(payload)

    assert recovered == evidence


def test_pipeline_evidence_roundtrip_accepts_custom_source() -> None:
    evidence = _sample_evidence()
    evidence = replace(evidence, source="custom_probe")

    payload = pipeline_evidence_to_dict(evidence)
    recovered = pipeline_evidence_from_dict(payload)

    assert recovered == evidence


def test_pipeline_evidence_missing_optional_seq_defaults_to_none() -> None:
    payload = pipeline_evidence_to_dict(_sample_evidence())
    payload.pop("evaluation_seq")
    recovered = pipeline_evidence_from_dict(payload)
    assert recovered.evaluation_seq is None


def test_generation_roundtrip() -> None:
    evidence = _sample_evidence()
    generation = Generation(number=1, evidence=(evidence,))
    payload = generation_to_dict(generation)
    recovered = generation_from_dict(payload)
    assert recovered == generation


def test_pipeline_evidence_rejects_invalid_status() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    payload["status"] = "BOGUS"
    with pytest.raises(ValueError, match="status"):
        pipeline_evidence_from_dict(payload)


def test_pipeline_evidence_rejects_naive_timestamp() -> None:
    evidence = _sample_evidence()
    evidence = replace(evidence, timestamp=datetime(2026, 1, 1, 12, 0, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        pipeline_evidence_to_dict(evidence)


def test_pipeline_evidence_rejects_non_json_custom() -> None:
    evidence = _sample_evidence()
    evidence = replace(evidence, custom={"bad": object()})
    with pytest.raises(ValueError, match="JSON scalar"):
        pipeline_evidence_to_dict(evidence)


def test_pipeline_evidence_requires_pipeline_json() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    payload.pop("pipeline_json")
    with pytest.raises(ValueError, match="pipeline_json"):
        pipeline_evidence_from_dict(payload)


def test_pipeline_evidence_rejects_pipeline_json_missing_algorithms() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    payload["pipeline_json"] = {"nope": []}
    with pytest.raises(ValueError, match="algorithms"):
        pipeline_evidence_from_dict(payload)


def test_pipeline_evidence_rejects_pipeline_json_malformed_algorithm_entry() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    payload["pipeline_json"] = {"algorithms": [{"name": "X", "module": "m"}]}
    with pytest.raises(ValueError, match="params"):
        pipeline_evidence_from_dict(payload)


def test_pipeline_evidence_rejects_non_json_pipeline_params() -> None:
    evidence = _sample_evidence()
    payload = pipeline_evidence_to_dict(evidence)
    payload["pipeline_json"] = {
        "algorithms": [{"name": "X", "module": "m", "params": {"bad": object()}}]
    }
    with pytest.raises(ValueError, match="JSON value"):
        pipeline_evidence_from_dict(payload)
