from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import pytest

from hypergoal.observability import (
    LoggingObserver,
    ModelProbabilitiesArtifactObserver,
    SamplingSummaryArtifactObserver,
    SearchObserver,
    combine_observers,
)
from hypergoal.observability.observer_compat import call_pipeline_sampled
from hypergoal.optimization.search.model_probabilities_artifact import (
    MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE,
)
from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.search.model_updates import (
    MODEL_UPDATES_SCHEMA_VERSION,
    ModelDriftSummary,
    ModelUpdateRecord,
)
from hypergoal.optimization.sampling.model import ProbabilityModel


def test_logging_observer_attaches_structured_fields(caplog) -> None:
    caplog.set_level(logging.INFO, logger="hypergoal.optimization.search")

    obs = LoggingObserver(run_id="run-1")
    evidence = PipelineEvidence(
        run_id="run-1",
        evaluation_id="eval-1",
        generation=0,
        evaluation_seq=7,
        pipeline_repr="pipe",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Pipeline",
                    "module": "hypergoal.tests.observability.test_observers",
                    "params": {},
                }
            ]
        },
        pipeline_hash="hash",
        source="base_no_hyperpriors",
        sampler_trace={},
        status="SUCCESS",
        fitness=(1.0,),
    )

    obs.on_evaluation_end(evidence)

    records = [r for r in caplog.records if r.name == "hypergoal.optimization.search"]
    assert records
    r0 = records[-1]
    assert getattr(r0, "run_id") == "run-1"
    assert getattr(r0, "evaluation_id") == "eval-1"
    assert getattr(r0, "evaluation_seq") == 7
    assert getattr(r0, "generation") == 0
    assert getattr(r0, "pipeline_hash") == "hash"
    assert getattr(r0, "status") == "SUCCESS"
    assert getattr(r0, "source") == "base_no_hyperpriors"


@dataclass(slots=True)
class _BoomObserver:
    def on_run_start(self, state: object) -> None:
        _ = state
        raise RuntimeError("boom")

    def on_generation_start(self, state: object, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self, state: object, pipeline_repr: str, source: str
    ) -> None:
        _ = state, pipeline_repr, source

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        _ = evidence

    def on_generation_end(self, generation) -> None:  # noqa: ANN001
        _ = generation

    def on_run_end(self, results) -> None:  # noqa: ANN001
        _ = results

    @property
    def should_stop(self) -> bool:
        return False


@dataclass(slots=True)
class _RecordingObserver:
    called: bool = False

    def on_run_start(self, state: object) -> None:
        _ = state
        self.called = True

    def on_generation_start(self, state: object, generation: int) -> None:
        _ = state, generation

    def on_pipeline_sampled(
        self, state: object, pipeline_repr: str, source: str
    ) -> None:
        _ = state, pipeline_repr, source

    def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
        _ = evidence

    def on_generation_end(self, generation) -> None:  # noqa: ANN001
        _ = generation

    def on_run_end(self, results) -> None:  # noqa: ANN001
        _ = results

    @property
    def should_stop(self) -> bool:
        return False


def test_combine_observers_is_best_effort_by_default() -> None:
    a = _BoomObserver()
    b = _RecordingObserver()
    combined: SearchObserver = combine_observers([a, b], strict=False)
    combined.on_run_start(object())
    assert b.called is True


def test_combine_observers_should_stop_aggregates() -> None:
    class _StopObserver:
        @property
        def should_stop(self) -> bool:
            return True

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self, state: object, pipeline_repr: str, source: str
        ) -> None:
            _ = state, pipeline_repr, source

        def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    combined = combine_observers([_RecordingObserver(), _StopObserver()], strict=False)
    assert bool(getattr(combined, "should_stop", False)) is True


def test_combine_observers_pipeline_sampled_supports_legacy_and_extended() -> None:
    calls: list[tuple[str, str | None, dict[str, object] | None, int | None]] = []

    class _LegacyObserver:
        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self, state: object, pipeline_repr: str, source: str
        ) -> None:
            _ = state, source
            calls.append((pipeline_repr, None, None, None))

        def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    class _ExtendedObserver(_LegacyObserver):
        def on_pipeline_sampled(  # type: ignore[override]
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None = None,
            pipeline_json: dict[str, object] | None = None,
            sample_seq: int | None = None,
        ) -> None:
            _ = state, source
            calls.append((pipeline_repr, pipeline_hash, pipeline_json, sample_seq))

    combined = combine_observers([_LegacyObserver(), _ExtendedObserver()], strict=False)
    combined.on_pipeline_sampled(
        object(),
        "pipe()",
        "base",
        "abc123",
        {"algorithms": [{"name": "Pipe", "module": "pkg", "params": {}}]},
        7,
    )

    assert ("pipe()", None, None, None) in calls
    assert (
        "pipe()",
        "abc123",
        {"algorithms": [{"name": "Pipe", "module": "pkg", "params": {}}]},
        7,
    ) in calls


def test_combine_observers_evaluation_start_supports_legacy_and_extended() -> None:
    calls: list[tuple[int, int | None]] = []

    class _LegacyObserver:
        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self, state: object, pipeline_repr: str, source: str
        ) -> None:
            _ = state, pipeline_repr, source

        def on_evaluation_start(
            self,
            state: object,
            generation: int,
            pipeline_hash: str,
            source: str,
            index: int,
            total: int,
            evaluation_seq: int,
        ) -> None:
            _ = state, generation, pipeline_hash, source, index, total
            calls.append((evaluation_seq, None))

        def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    class _ExtendedObserver(_LegacyObserver):
        def on_evaluation_start(  # type: ignore[override]
            self,
            state: object,
            generation: int,
            pipeline_hash: str,
            source: str,
            index: int,
            total: int,
            evaluation_seq: int,
            sample_seq: int | None = None,
        ) -> None:
            _ = state, generation, pipeline_hash, source, index, total
            calls.append((evaluation_seq, sample_seq))

    combined = combine_observers([_LegacyObserver(), _ExtendedObserver()], strict=False)
    combined.on_evaluation_start(
        object(),
        0,
        "hash-1",
        "effective",
        1,
        2,
        11,
        19,
    )

    assert (11, None) in calls
    assert (11, 19) in calls


def test_combine_observers_forwards_model_update_batches() -> None:
    calls: list[int] = []

    class _ModelUpdateObserver:
        @property
        def should_stop(self) -> bool:
            return False

        def on_run_start(self, state: object) -> None:
            _ = state

        def on_generation_start(self, state: object, generation: int) -> None:
            _ = state, generation

        def on_pipeline_sampled(
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None = None,
        ) -> None:
            _ = state, pipeline_repr, source, pipeline_hash

        def on_evaluation_end(self, evidence: PipelineEvidence) -> None:
            _ = evidence

        def on_generation_end(self, generation) -> None:  # noqa: ANN001
            _ = generation

        def on_model_update_batch(  # noqa: ANN001
            self,
            state: object,
            generation: int,
            updates: list[object],
            summary: object,
        ) -> None:
            _ = state, generation, summary
            calls.append(len(updates))

        def on_run_end(self, results) -> None:  # noqa: ANN001
            _ = results

    update = ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        method="boolean",
        target="TGT",
        value=True,
        n_options=None,
        mode="compact",
        before={"p_true": 0.5},
        after={"p_true": 0.8},
        delta={"p_true": 0.3, "signed_delta": 0.3, "abs_delta": 0.3},
    )
    summary = ModelDriftSummary(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id="run-1",
        generation=0,
        updates_total=1,
        updates_by_method={"boolean": 1},
        abs_delta_by_method={"boolean": 0.3},
        top_target_deltas=[
            {
                "target": "TGT",
                "abs_delta": 0.3,
                "signed_delta": 0.3,
                "updates": 1,
            }
        ],
        source_counts={"base": 1},
        parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
    )

    combined = combine_observers([_ModelUpdateObserver()], strict=False)
    combined.on_model_update_batch(object(), 0, [update], summary)
    assert calls == [1]


def _sample_update(*, run_id: str = "run-1", generation: int = 0) -> ModelUpdateRecord:
    return ModelUpdateRecord(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id=run_id,
        generation=generation,
        evaluation_id="eval-1",
        evaluation_seq=1,
        pipeline_hash="pipe-1",
        source="base",
        reward=1.0,
        method="boolean",
        target="A_flag",
        value=True,
        n_options=None,
        mode="compact",
        before={"p_true": 0.5},
        after={"p_true": 0.7},
        delta={"p_true": 0.2, "signed_delta": 0.2, "abs_delta": 0.2},
    )


def _sample_summary(*, run_id: str = "run-1", generation: int = 0) -> ModelDriftSummary:
    return ModelDriftSummary(
        schema_version=MODEL_UPDATES_SCHEMA_VERSION,
        timestamp="2026-01-01T00:00:00+00:00",
        run_id=run_id,
        generation=generation,
        updates_total=1,
        updates_by_method={"boolean": 1},
        abs_delta_by_method={"boolean": 0.2},
        top_target_deltas=[
            {
                "target": "A_flag",
                "abs_delta": 0.2,
                "signed_delta": 0.2,
                "updates": 1,
            }
        ],
        source_counts={"base": 1},
        parameter_counts={"categorical": 0, "boolean": 1, "numeric": 0},
    )


def test_model_probabilities_observer_writes_one_artifact_per_generation(
    tmp_path,
) -> None:
    state = type(
        "_State",
        (),
        {"run_id": "run-1", "base_model": ProbabilityModel()},
    )()
    state.base_model.set_boolean("A_flag", p_true=0.7)

    observer = ModelProbabilitiesArtifactObserver(output_dir=tmp_path / "artifacts")
    update = _sample_update()
    summary = _sample_summary()

    observer.on_model_update_batch(state, 0, [update], summary)
    observer.on_model_update_batch(state, 0, [update], summary)

    files = sorted((tmp_path / "artifacts").glob("model_probabilities.raw.g*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["artifact_type"] == MODEL_PROBABILITIES_RAW_ARTIFACT_TYPE
    assert payload["generation"] == 0


def test_model_probabilities_observer_skips_empty_update_batches(tmp_path) -> None:
    state = type(
        "_State",
        (),
        {"run_id": "run-1", "base_model": ProbabilityModel()},
    )()
    observer = ModelProbabilitiesArtifactObserver(output_dir=tmp_path / "artifacts")

    observer.on_model_update_batch(state, 0, [], _sample_summary())
    files = sorted((tmp_path / "artifacts").glob("model_probabilities.raw.g*.json"))
    assert files == []


def test_model_probabilities_observer_resets_directory_on_rerun(tmp_path) -> None:
    state = type(
        "_State",
        (),
        {"run_id": "run-1", "base_model": ProbabilityModel()},
    )()
    state.base_model.set_boolean("A_flag", p_true=0.7)
    observer = ModelProbabilitiesArtifactObserver(output_dir=tmp_path / "artifacts")

    update = _sample_update(run_id="run-1")
    summary = _sample_summary(run_id="run-1")

    observer.on_run_start(state)
    observer.on_model_update_batch(state, 0, [update], summary)

    stale_file = tmp_path / "artifacts" / "stale.txt"
    stale_file.write_text("stale", encoding="utf-8")
    stale_dir = tmp_path / "artifacts" / "old"
    stale_dir.mkdir(parents=True)
    (stale_dir / "nested.txt").write_text("nested", encoding="utf-8")

    state.base_model.set_boolean("A_flag", p_true=0.9)
    observer.on_run_start(state)
    observer.on_model_update_batch(state, 0, [update], summary)

    files = sorted((tmp_path / "artifacts").glob("model_probabilities.raw.g*.json"))
    assert len(files) == 1
    assert stale_file.exists() is False
    assert stale_dir.exists() is False

    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-1"
    assert payload["generation"] == 0
    assert payload["boolean"]["A_flag"]["p_true"] == 0.9


def test_model_probabilities_observer_supports_same_generation_across_runs(
    tmp_path,
) -> None:
    observer = ModelProbabilitiesArtifactObserver(output_dir=tmp_path / "artifacts")

    state_run_1 = type(
        "_State",
        (),
        {"run_id": "run-1", "base_model": ProbabilityModel()},
    )()
    state_run_1.base_model.set_boolean("A_flag", p_true=0.7)

    state_run_2 = type(
        "_State",
        (),
        {"run_id": "run-2", "base_model": ProbabilityModel()},
    )()
    state_run_2.base_model.set_boolean("A_flag", p_true=0.2)

    observer.on_run_start(state_run_1)
    observer.on_model_update_batch(
        state_run_1,
        0,
        [_sample_update(run_id="run-1", generation=0)],
        _sample_summary(run_id="run-1", generation=0),
    )

    observer.on_run_start(state_run_2)
    observer.on_model_update_batch(
        state_run_2,
        0,
        [_sample_update(run_id="run-2", generation=0)],
        _sample_summary(run_id="run-2", generation=0),
    )

    files = sorted((tmp_path / "artifacts").glob("model_probabilities.raw.g*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-2"
    assert payload["generation"] == 0
    assert payload["boolean"]["A_flag"]["p_true"] == 0.2


def test_model_probabilities_observer_resolves_default_output_dir_from_artifacts_root(
    tmp_path,
) -> None:
    artifacts_root = tmp_path / "run" / "artifacts"
    state = type(
        "_State",
        (),
        {
            "run_id": "run-1",
            "base_model": ProbabilityModel(),
            "artifacts_root": artifacts_root,
        },
    )()
    state.base_model.set_boolean("A_flag", p_true=0.7)

    observer = ModelProbabilitiesArtifactObserver()
    observer.on_run_start(state)
    observer.on_model_update_batch(state, 0, [_sample_update()], _sample_summary())

    output_dir = artifacts_root / "model_probabilities_raw"
    files = sorted(output_dir.glob("model_probabilities.raw.g*.json"))
    assert len(files) == 1
    assert files[0].parent == output_dir


def test_model_probabilities_observer_rejects_invalid_dir_name() -> None:
    with pytest.raises(ValueError, match="single path segment"):
        ModelProbabilitiesArtifactObserver(dir_name="nested/path")


def test_sampling_summary_observer_emits_and_cleans(tmp_path) -> None:
    class _State:
        run_id = "run-1"

    output_dir = tmp_path / "sampling"
    stale = output_dir / "gen_9999" / "sampling_summary.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale\n", encoding="utf-8")

    obs = SamplingSummaryArtifactObserver(output_dir=output_dir)
    obs.on_run_start(_State())

    assert not stale.exists()

    evidence = (
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="e1",
            generation=0,
            pipeline_repr="p1",
            pipeline_json={},
            pipeline_hash="h1",
            source="base_no_hyperpriors",
            sampler_trace={},
            status="SUCCESS",
            fitness=(1.0,),
            custom={"epsilon_greed": False},
        ),
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="e2",
            generation=0,
            pipeline_repr="p2",
            pipeline_json={},
            pipeline_hash="h2",
            source="hyperpriors_effective",
            sampler_trace={},
            status="ERROR",
            fitness=None,
            custom={"epsilon_greed": False},
        ),
        PipelineEvidence(
            run_id="run-1",
            evaluation_id="e3",
            generation=0,
            pipeline_repr="p3",
            pipeline_json={},
            pipeline_hash="h3",
            source="epsilon",
            sampler_trace={},
            status="SUCCESS",
            fitness=(0.5,),
            custom={"epsilon_greed": True},
        ),
    )

    from hypergoal.optimization.evidence.types import Generation

    obs.on_generation_end(Generation(number=0, evidence=evidence))

    out = output_dir / "gen_0000" / "sampling_summary.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "sampling.summary"
    assert payload["run_id"] == "run-1"
    assert payload["generation"] == 0
    assert payload["counts_by_source"]["base_no_hyperpriors"] == 1
    assert payload["counts_by_source"]["hyperpriors_effective"] == 1
    assert payload["epsilon_greed_true"] == 1


def test_sampling_summary_observer_resolves_default_output_dir_from_artifacts_root(
    tmp_path,
) -> None:
    artifacts_root = tmp_path / "run" / "artifacts"
    state = type(
        "_State",
        (),
        {"run_id": "run-1", "artifacts_root": artifacts_root},
    )()

    obs = SamplingSummaryArtifactObserver()
    obs.on_run_start(state)

    from hypergoal.optimization.evidence.types import Generation

    obs.on_generation_end(Generation(number=0, evidence=()))

    out = artifacts_root / "sampling" / "gen_0000" / "sampling_summary.json"
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-1"
    assert payload["generation"] == 0


def test_sampling_summary_observer_rejects_invalid_dir_name() -> None:
    with pytest.raises(ValueError, match="single path segment"):
        SamplingSummaryArtifactObserver(dir_name="nested/path")


def test_observer_hook_type_error_propagates_without_retry() -> None:
    calls: list[int] = []

    class _FailingObserver:
        def on_pipeline_sampled(
            self,
            state: object,
            pipeline_repr: str,
            source: str,
            pipeline_hash: str | None,
            pipeline_json: dict[str, object] | None,
        ) -> None:
            _ = state, pipeline_repr, source, pipeline_hash, pipeline_json
            calls.append(1)
            raise TypeError("boom")

    with pytest.raises(TypeError, match="boom"):
        call_pipeline_sampled(
            _FailingObserver().on_pipeline_sampled,
            state=object(),
            pipeline_repr="pipe()",
            source="base",
            pipeline_hash="abc123",
            pipeline_json=None,
            sample_seq=3,
        )

    assert calls == [1]
