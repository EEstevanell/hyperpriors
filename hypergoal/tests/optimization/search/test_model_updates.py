from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelDriftSummary,
    ModelUpdateEvent,
    ModelUpdateRecord,
    build_model_update_record,
    capture_update_state,
    load_model_drift_summaries,
    load_model_update_records,
    summarize_generation_updates,
)
from hypergoal.optimization.sampling.model import ProbabilityModel


def _make_update(
    *,
    target: str,
    method: str,
    abs_delta: float,
    signed_delta: float,
    source: str = "base",
) -> ModelUpdateRecord:
    return ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source=source,
        reward=1.0,
        method=method,
        target=target,
        value=True if method == "boolean" else 0,
        n_options=2 if method in {"categorical", "choice"} else None,
        mode="compact",
        before={"x": 0.0},
        after={"x": 1.0},
        delta={"abs_delta": abs_delta, "signed_delta": signed_delta},
    )


def test_build_model_update_record_full_mode_includes_categorical_vectors() -> None:
    model = ProbabilityModel()
    model.set_categorical("CTX", weights=[0.5, 0.5])
    event = ModelUpdateEvent(method="categorical", target="CTX", value=1, n_options=2)
    before = capture_update_state(model, event)
    model.set_categorical("CTX", weights=[0.25, 0.75] if event.value == 1 else [0.75, 0.25])
    after = capture_update_state(model, event)

    record = build_model_update_record(
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        event=event,
        mode="full",
        before=before,
        after=after,
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert "weights" in record.before
    assert "weights" in record.after
    assert "weights" in record.delta
    assert float(record.delta["chosen_weight"]) > 0.0


def test_model_update_record_roundtrip_preserves_option_metadata() -> None:
    record = ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        method="categorical",
        target="Algorithm_optimizer",
        value=1,
        n_options=3,
        mode="full",
        before={
            "chosen_weight": 1.0,
            "chosen_probability": 0.333,
            "weights": [1.0, 1.0, 1.0],
        },
        after={
            "chosen_weight": 2.0,
            "chosen_probability": 0.5,
            "weights": [1.0, 2.0, 1.0],
        },
        delta={
            "chosen_weight": 1.0,
            "chosen_probability": 0.1667,
            "weights": [0.0, 1.0, 0.0],
            "abs_delta": 1.0,
            "signed_delta": 1.0,
        },
        option_label="sgd",
        option_catalog=("adam", "sgd", "rmsprop"),
    )

    loaded = ModelUpdateRecord.from_dict(record.to_dict())

    assert loaded.option_label == "sgd"
    assert loaded.option_catalog == ("adam", "sgd", "rmsprop")


def test_model_update_record_from_dict_accepts_legacy_payload_without_option_metadata() -> (
    None
):
    legacy_payload = {
        "schema_version": MODEL_UPDATES_SCHEMA_VERSION,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": "run-legacy",
        "generation": 0,
        "evaluation_id": "eval-1",
        "evaluation_seq": 1,
        "pipeline_hash": "pipe-1",
        "source": "base",
        "reward": 1.0,
        "method": "boolean",
        "target": "TGT",
        "value": True,
        "n_options": None,
        "mode": "compact",
        "before": {"p_true": 0.5},
        "after": {"p_true": 0.7},
        "delta": {"p_true": 0.2, "signed_delta": 0.2, "abs_delta": 0.2},
    }

    loaded = ModelUpdateRecord.from_dict(legacy_payload)

    assert loaded.option_label is None
    assert loaded.option_catalog is None


def test_model_update_record_from_dict_rejects_malformed_option_catalog() -> None:
    payload = {
        "schema_version": MODEL_UPDATES_SCHEMA_VERSION,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": "run-1",
        "generation": 0,
        "evaluation_id": "eval-1",
        "evaluation_seq": 1,
        "pipeline_hash": "pipe-1",
        "source": "base",
        "reward": 1.0,
        "method": "categorical",
        "target": "Algorithm_optimizer",
        "value": 1,
        "n_options": 2,
        "option_label": "sgd",
        "option_catalog": [
            {"option_idx": 0, "label": "adam"},
            {"option_idx": "bad", "label": "sgd"},
        ],
        "mode": "compact",
        "before": {"chosen_weight": 1.0, "chosen_probability": 0.5},
        "after": {"chosen_weight": 2.0, "chosen_probability": 2.0 / 3.0},
        "delta": {
            "chosen_weight": 1.0,
            "chosen_probability": 1.0 / 6.0,
            "abs_delta": 1.0,
            "signed_delta": 1.0,
        },
    }

    with pytest.raises(ValueError, match="option_idx must be an int"):
        ModelUpdateRecord.from_dict(payload)


def test_model_update_record_from_dict_rejects_option_label_for_non_categorical() -> (
    None
):
    payload = {
        "schema_version": MODEL_UPDATES_SCHEMA_VERSION,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": "run-1",
        "generation": 0,
        "evaluation_id": "eval-1",
        "evaluation_seq": 1,
        "pipeline_hash": "pipe-1",
        "source": "base",
        "reward": 1.0,
        "method": "boolean",
        "target": "TGT",
        "value": True,
        "n_options": None,
        "option_label": "unexpected",
        "mode": "compact",
        "before": {"p_true": 0.5},
        "after": {"p_true": 0.7},
        "delta": {"p_true": 0.2, "signed_delta": 0.2, "abs_delta": 0.2},
    }

    with pytest.raises(ValueError, match="option_label must be null"):
        ModelUpdateRecord.from_dict(payload)


def test_build_model_update_record_compact_mode_omits_full_vectors() -> None:
    model = ProbabilityModel()
    model.set_categorical("CTX", weights=[0.5, 0.5])
    event = ModelUpdateEvent(method="categorical", target="CTX", value=0, n_options=2)
    before = capture_update_state(model, event)
    model.set_categorical("CTX", weights=[0.25, 0.75] if event.value == 1 else [0.75, 0.25])
    after = capture_update_state(model, event)

    record = build_model_update_record(
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        event=event,
        mode="compact",
        before=before,
        after=after,
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert "weights" not in record.before
    assert "weights" not in record.after
    assert "weights" not in record.delta


def test_summarize_generation_updates_ranks_top_targets_deterministically() -> None:
    updates = [
        _make_update(
            target="B",
            method="boolean",
            abs_delta=0.5,
            signed_delta=0.5,
            source="base",
        ),
        _make_update(
            target="A",
            method="boolean",
            abs_delta=0.5,
            signed_delta=-0.5,
            source="effective",
        ),
        _make_update(
            target="C",
            method="categorical",
            abs_delta=0.1,
            signed_delta=0.1,
            source="base",
        ),
    ]
    summary = summarize_generation_updates(
        run_id="run-1",
        generation=0,
        updates=updates,
        top_targets=2,
        parameter_counts={"categorical": 4, "boolean": 2, "numeric": 1},
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert summary.updates_total == 3
    assert summary.top_target_deltas[0]["target"] == "A"
    assert summary.top_target_deltas[1]["target"] == "B"
    assert summary.source_counts == {"base": 2, "effective": 1}
    assert summary.parameter_counts == {"categorical": 4, "boolean": 2, "numeric": 1}


def test_model_update_loaders_and_schema_validation(tmp_path: Path) -> None:
    update = _make_update(
        target="CTX",
        method="boolean",
        abs_delta=0.2,
        signed_delta=0.2,
    )
    update_payload = update.to_dict()
    update_payload["future_field"] = "ok"

    summary = ModelDriftSummary(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        updates_total=1,
        updates_by_method={"boolean": 1},
        abs_delta_by_method={"boolean": 0.2},
        top_target_deltas=[
            {
                "target": "CTX",
                "abs_delta": 0.2,
                "signed_delta": 0.2,
                "updates": 1,
            }
        ],
        source_counts={"base": 1},
        parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
    )
    summary_payload = summary.to_dict()
    summary_payload["future_field"] = "ok"

    updates_path = tmp_path / "model_updates.jsonl"
    updates_path.write_text(json.dumps(update_payload) + "\n", encoding="utf-8")
    summaries_path = tmp_path / "model_drift_summary.jsonl"
    summaries_path.write_text(json.dumps(summary_payload) + "\n", encoding="utf-8")

    loaded_updates = load_model_update_records(updates_path)
    loaded_summaries = load_model_drift_summaries(summaries_path)

    assert len(loaded_updates) == 1
    assert len(loaded_summaries) == 1
    assert loaded_summaries[0].parameter_counts["boolean"] == 1

    invalid = dict(update.to_dict())
    invalid["method"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported method"):
        ModelUpdateRecord.from_dict(invalid)
