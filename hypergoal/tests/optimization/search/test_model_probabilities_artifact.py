from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.optimization.search.model_probabilities_artifact import (
    MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE,
    build_model_probabilities_raw_payload,
    load_model_probabilities_raw_payload,
    validate_model_probabilities_raw_payload,
)
from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelUpdateRecord,
)
from hypergoal.optimization.sampling.model import ProbabilityModel


def _make_update(
    *,
    method: str,
    target: str,
    value: int | float | bool | None,
    signed_delta: float,
    abs_delta: float,
) -> ModelUpdateRecord:
    return ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        method=method,
        target=target,
        value=value,
        n_options=None,
        mode="compact",
        before={"x": 0.0},
        after={"x": 1.0},
        delta={"signed_delta": signed_delta, "abs_delta": abs_delta},
    )


def _sample_model() -> ProbabilityModel:
    model = ProbabilityModel()
    model.update_pipe_node_weight("A", step=0.5)
    model.update_pipe_transition_delta("__START__", "A", step=0.25)
    model.set_categorical("A_choice", weights=[1.0, 2.0])
    model.set_boolean("A_flag", p_true=0.7)
    model.set_numeric("A_alpha", mean=0.2, dev=0.05)
    model.set_numeric_clamp("A_alpha", min=0.0, max=1.0)
    return model


def test_build_model_probabilities_raw_payload_includes_required_fields() -> None:
    model = _sample_model()
    updates = [
        _make_update(
            method="boolean",
            target="A_flag",
            value=True,
            signed_delta=0.2,
            abs_delta=0.2,
        ),
        _make_update(
            method="pipe_node",
            target="A",
            value=None,
            signed_delta=0.5,
            abs_delta=0.5,
        ),
    ]

    payload = build_model_probabilities_raw_payload(
        run_id="run-1",
        generation=0,
        model=model,
        updates=updates,
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert payload["artifact_type"] == MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE
    assert payload["run_id"] == "run-1"
    assert payload["generation"] == 0
    assert "pipe_node_weight" in payload
    assert "pipe_transition_delta" in payload
    assert "categorical" in payload
    assert "boolean" in payload
    assert "numeric" in payload
    assert "numeric_clamp" in payload

    deltas = payload["deltas"]
    assert isinstance(deltas, dict)
    updates_payload = deltas["updates"]
    assert isinstance(updates_payload, list)
    assert len(updates_payload) == 2
    totals_by_method = deltas["totals_by_method"]
    assert isinstance(totals_by_method, dict)
    assert totals_by_method["boolean"]["updates"] == 1
    assert totals_by_method["pipe_node"]["updates"] == 1

    totals_by_target = deltas["totals_by_target"]
    assert isinstance(totals_by_target, list)
    assert totals_by_target[0]["target"] == "A"
    assert totals_by_target[1]["target"] == "A_flag"


def test_build_model_probabilities_raw_payload_is_deterministic() -> None:
    model = _sample_model()
    updates = [
        _make_update(
            method="boolean",
            target="A_flag",
            value=True,
            signed_delta=0.2,
            abs_delta=0.2,
        )
    ]

    payload_a = build_model_probabilities_raw_payload(
        run_id="run-1",
        generation=0,
        model=model,
        updates=updates,
        timestamp="2026-01-01T00:00:00+00:00",
    )
    payload_b = build_model_probabilities_raw_payload(
        run_id="run-1",
        generation=0,
        model=model,
        updates=updates,
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert payload_a == payload_b


def test_validate_model_probabilities_raw_payload_rejects_missing_keys() -> None:
    model = _sample_model()
    payload = build_model_probabilities_raw_payload(
        run_id="run-1",
        generation=0,
        model=model,
        updates=[],
        timestamp="2026-01-01T00:00:00+00:00",
    )
    payload.pop("artifact_type")

    with pytest.raises(ValueError, match="Missing required payload keys"):
        validate_model_probabilities_raw_payload(payload)


def test_load_model_probabilities_raw_payload_roundtrip(tmp_path: Path) -> None:
    model = _sample_model()
    payload = build_model_probabilities_raw_payload(
        run_id="run-1",
        generation=0,
        model=model,
        updates=[],
        timestamp="2026-01-01T00:00:00+00:00",
    )
    path = tmp_path / "model_probabilities.raw.g0.json"
    path.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")

    loaded = load_model_probabilities_raw_payload(path)
    assert loaded == payload
