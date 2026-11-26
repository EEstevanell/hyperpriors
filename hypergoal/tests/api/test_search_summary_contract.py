from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

import hypergoal.api.automl as automl_module
from hypergoal.api import (
    AutoML,
    RunConfig,
    RunIOConfig,
    RunLoggingConfig,
    RunSearchConfig,
    SearchRunFailedError,
    SearchSpace,
)
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.metrics import metric
from hypergoal.core.grammar.cfg import select_algorithm
from hypergoal.types import Vector

_SEARCH_REGISTRY_SELECTOR = object


@metric(maximize=True)
def hg_test_search_summary_metric(x: Vector) -> float:
    _ = x
    return 0.0


OBJECTIVES: Final = (hg_test_search_summary_metric,)


class IdentityVectorAlgorithm(AlgorithmBase):
    def run(self, x: Vector) -> Vector:
        return x


class EmptySearch:
    last_termination_reason = "max_generations_reached"

    def run(self, initial_state, evaluator, *, max_generations: int):  # noqa: ANN001
        _ = initial_state, evaluator, max_generations
        return []


class ExplodingSearch:
    def run(self, initial_state, evaluator, *, max_generations: int):  # noqa: ANN001
        _ = initial_state, evaluator, max_generations
        raise RuntimeError("boom")


class ErrorReasonNoExceptionSearch:
    last_termination_reason = "error"

    def run(self, initial_state, evaluator, *, max_generations: int):  # noqa: ANN001
        _ = initial_state, evaluator, max_generations
        return []


@pytest.fixture()
def isolated_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry.registry import _ALIASES, _REGISTRY

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)


def _build_run_config(
    *,
    run_root: Path,
    run_id: str,
    search_algorithm: object,
) -> RunConfig:
    return RunConfig(
        io=RunIOConfig(run_root=run_root, run_id=run_id),
        search=RunSearchConfig(
            search_space=SearchSpace(algorithms=[IdentityVectorAlgorithm]),
            search_algorithm=search_algorithm,
            max_generations=1,
        ),
        logging=RunLoggingConfig(search_log_mode="plain"),
    )


def test_search_persists_canonical_summary_on_success(tmp_path: Path) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "summary-success"

    run = automl.search(
        prepared,
        run=_build_run_config(
            run_root=run_root,
            run_id="summary-success",
            search_algorithm=EmptySearch(),
        ),
    )

    assert run.success is True
    assert run.termination_reason == "max_generations_reached"
    assert run.error_message is None

    summary = run.load_search_summary()
    assert summary["schema_version"] == "search_summary.v1"
    assert summary["run_id"] == run.run_id
    assert summary["run_root"] == str(run.run_root)
    assert summary["success"] is True
    assert summary["termination_reason"] == "max_generations_reached"
    assert summary["error_message"] is None
    assert summary["total_evaluated"] == 0
    assert summary["success_count"] == 0
    assert summary["error_count"] == 0
    assert summary["pareto_size"] == len(run.results)

    artifacts = summary["artifacts"]
    assert artifacts["evidence_root"] == str(run.evidence_root)
    assert artifacts["events_jsonl"] == str(run.artifacts_root / "events.jsonl")
    assert artifacts["best_candidates_json"] == str(
        run.artifacts_root / "best_candidates.json"
    )
    assert artifacts["run_config_json"] == str(run.run_config_metadata_path)


def test_search_persists_reachable_search_registry_manifest_for_nested_selectors(
    tmp_path: Path,
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    def _inner_run(self, x: Vector) -> Vector:
        return x

    @register_algorithm(tags=["manifest-inner"])
    class InnerVectorAlgorithm(AlgorithmBase):
        def run(self, x: Vector) -> Vector:
            return x

    globals()["_SEARCH_REGISTRY_SELECTOR"] = select_algorithm(
        Vector,
        Vector,
        include_tags=["manifest-inner"],
    )

    @register_algorithm(tags=["manifest-outer"])
    class OuterVectorAlgorithm(AlgorithmBase):
        def __init__(self, inner: _SEARCH_REGISTRY_SELECTOR) -> None:
            self.inner = inner

        def run(self, x: Vector) -> Vector:
            return _inner_run(self, x)

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "summary-registry-manifest"

    run = automl.search(
        prepared,
        run=RunConfig(
            io=RunIOConfig(run_root=run_root, run_id="summary-registry-manifest"),
            search=RunSearchConfig(
                search_space=SearchSpace(algorithms=[OuterVectorAlgorithm]),
                search_algorithm=EmptySearch(),
                max_generations=1,
            ),
            logging=RunLoggingConfig(search_log_mode="plain"),
        ),
    )

    manifest_path = run.run_root / "meta" / "search_registry_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert run.success is True
    assert payload["run_id"] == run.run_id
    assert payload["resolved_top_level_algorithms"] == ["OuterVectorAlgorithm"]
    reachable = {
        item["algorithm_id"]: item for item in payload["reachable_algorithms"]
    }
    assert set(reachable) == {"OuterVectorAlgorithm", "InnerVectorAlgorithm"}
    assert reachable["OuterVectorAlgorithm"]["roles"] == ["top_level"]
    assert reachable["InnerVectorAlgorithm"]["roles"] == ["nested"]
    assert payload["selector_bindings"] == [
        {
            "owner_algorithm_id": "OuterVectorAlgorithm",
            "owner_module": OuterVectorAlgorithm.__module__,
            "owner_qualname": OuterVectorAlgorithm.__qualname__,
            "selector_depth": 1,
            "selector_target": "OuterVectorAlgorithm_inner",
            "selected_algorithm_id": "InnerVectorAlgorithm",
            "selected_module": InnerVectorAlgorithm.__module__,
            "selected_qualname": InnerVectorAlgorithm.__qualname__,
        }
    ]


def test_search_raises_typed_failure_and_persists_failure_summary(
    tmp_path: Path,
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "summary-failure"

    with pytest.raises(SearchRunFailedError) as excinfo:
        automl.search(
            prepared,
            run=_build_run_config(
                run_root=run_root,
                run_id="summary-failure",
                search_algorithm=ExplodingSearch(),
            ),
        )

    error = excinfo.value
    assert error.cause_type == "RuntimeError"
    assert error.cause_message == "boom"
    assert isinstance(error.__cause__, RuntimeError)

    failed_run = error.run
    assert failed_run.success is False
    assert failed_run.termination_reason == "error"
    assert failed_run.error_message == "RuntimeError: boom"

    summary = failed_run.load_search_summary()
    assert summary["success"] is False
    assert summary["termination_reason"] == "error"
    assert summary["error_message"] == "RuntimeError: boom"
    assert summary["artifacts"]["run_config_json"] == str(
        failed_run.run_config_metadata_path
    )


def test_search_raises_typed_failure_when_algorithm_reports_error_reason(
    tmp_path: Path,
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "summary-error-reason"

    with pytest.raises(SearchRunFailedError) as excinfo:
        automl.search(
            prepared,
            run=_build_run_config(
                run_root=run_root,
                run_id="summary-error-reason",
                search_algorithm=ErrorReasonNoExceptionSearch(),
            ),
        )

    error = excinfo.value
    assert error.cause_type == "RuntimeError"
    assert "termination_reason='error'" in error.cause_message
    assert isinstance(error.__cause__, RuntimeError)

    failed_run = error.run
    assert failed_run.success is False
    assert failed_run.termination_reason == "error"
    assert failed_run.error_message is not None
    assert "RuntimeError" in failed_run.error_message

    summary = failed_run.load_search_summary()
    assert summary["success"] is False
    assert summary["termination_reason"] == "error"
    assert isinstance(summary["error_message"], str)
    assert "RuntimeError" in summary["error_message"]


def test_search_run_load_search_summary_rejects_malformed_payload(
    tmp_path: Path,
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)

    run = automl.search(
        prepared,
        run=_build_run_config(
            run_root=tmp_path / "summary-malformed",
            run_id="summary-malformed",
            search_algorithm=EmptySearch(),
        ),
    )

    run.search_summary_path.write_text(
        json.dumps({"schema_version": "broken"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="search_summary.schema_version"):
        run.load_search_summary()


def test_canonical_summary_matches_telemetry_shared_terminal_fields(
    tmp_path: Path,
) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=_build_run_config(
            run_root=tmp_path / "summary-telemetry",
            run_id="summary-telemetry",
            search_algorithm=EmptySearch(),
        ),
    )

    summary = run.load_search_summary()
    telemetry_path = run.artifacts_root / "telemetry_run_summary.json"
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))

    assert summary["run_id"] == telemetry["run_id"]
    assert summary["termination_reason"] == telemetry["termination_reason"]
    assert summary["total_evaluated"] == telemetry["total_evaluated"]
    assert summary["artifacts"]["telemetry_run_summary_json"] == str(telemetry_path)


def test_run_end_and_summary_termination_reason_match(tmp_path: Path) -> None:
    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run = automl.search(
        prepared,
        run=_build_run_config(
            run_root=tmp_path / "summary-run-end-match",
            run_id="summary-run-end-match",
            search_algorithm=EmptySearch(),
        ),
    )

    summary = run.load_search_summary()
    events = [
        json.loads(line)
        for line in (run.artifacts_root / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    run_end = [event for event in events if event["event_type"] == "run_end"]
    assert len(run_end) == 1
    assert run_end[0]["payload"]["termination_reason"] == summary["termination_reason"]


def test_summary_persists_when_session_close_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _explode_close(self: object) -> None:  # noqa: ANN401
        _ = self
        raise RuntimeError("close boom")

    monkeypatch.setattr(
        automl_module.runtime_search_session.SearchSession, "close", _explode_close
    )

    automl = AutoML(input_types=[Vector], output_type=Vector)
    prepared = automl.prepare([1, 2, 3], objectives=OBJECTIVES)
    run_root = tmp_path / "summary-close-raises"

    with pytest.raises(RuntimeError, match="close boom"):
        automl.search(
            prepared,
            run=_build_run_config(
                run_root=run_root,
                run_id="summary-close-raises",
                search_algorithm=EmptySearch(),
            ),
        )

    summary_path = run_root / "meta" / "search_summary.json"
    assert summary_path.exists()
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload["run_id"] == "summary-close-raises"
