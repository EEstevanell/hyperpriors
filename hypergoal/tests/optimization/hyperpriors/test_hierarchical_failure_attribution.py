"""Failure attribution to the raising step in hierarchical prompts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import BooleanValue, ContinuousValue, select_algorithm
from hypergoal.core.pipeline import RaisingStep
from hypergoal.core.registry._testing import isolated_registry
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence import raising_step_custom_fields
from hypergoal.optimization.evidence.types import ExecutionStatusStr, PipelineEvidence
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_algorithm_summaries,
    build_cluster_digest,
    read_generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    render_failure_attribution_text,
    render_hierarchical_trace_line,
    render_pipeline_trace_line,
    render_top_failure_message_line,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
)
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    Seq,
    Stem,
    Target,
    VectorCategorical,
    Word,
)

_MODULE = (
    "hypergoal.tests.optimization.hyperpriors.test_hierarchical_failure_attribution"
)
_NOT_RECORDED = "not_recorded"


class InnerStem(AlgorithmBase):
    def run(self, x: Word) -> Stem:
        return x


class Host(AlgorithmBase):
    def __init__(
        self,
        inner: select_algorithm(Word, Stem, active_when="use_inner"),
        use_inner: BooleanValue() = True,
    ) -> None:
        self.inner = inner
        self.use_inner = use_inner

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class Scaler(AlgorithmBase):
    def __init__(self, with_mean: BooleanValue() = True) -> None:
        self.with_mean = with_mean

    def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
        return X


class Clf(AlgorithmBase):
    def __init__(self, alpha: ContinuousValue(0.0, 1.0) = 0.5) -> None:
        self.alpha = alpha

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        return y


@pytest.fixture()
def registry() -> Iterator[None]:
    with isolated_registry(InnerStem, Host, Scaler, Clf):
        yield


def _pipeline_json(*, use_inner: bool = True) -> dict[str, object]:
    steps: tuple[tuple[str, dict[str, JsonValue]], ...] = (
        (
            "Host",
            {
                "inner": {"algorithm": f"{_MODULE}.InnerStem", "params": {}},
                "use_inner": use_inner,
            },
        ),
        ("Scaler", {"with_mean": True}),
        ("Clf", {"alpha": 0.5}),
    )
    return {
        "algorithms": [
            {"name": name, "module": _MODULE, "params": params}
            for name, params in steps
        ]
    }


def _evidence(
    evaluation_id: str,
    *,
    status: ExecutionStatusStr = "SUCCESS",
    generation: int = 5,
    message: str | None = None,
    raising: RaisingStep | None | str = _NOT_RECORDED,
    error_type: str | None = None,
) -> PipelineEvidence:
    is_success = status == "SUCCESS"
    custom: dict[str, str | int | float | bool | None] = {"epsilon_greed": False}
    if not is_success and raising != _NOT_RECORDED:
        assert raising is None or isinstance(raising, RaisingStep)
        custom.update(raising_step_custom_fields(raising))
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr="Host -> Scaler -> Clf",
        pipeline_json=_pipeline_json(),
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace={},
        status=status,
        fitness=(0.8,) if is_success else None,
        error_type=None if is_success else (error_type or status),
        error_message=message,
        custom=custom,
    )


_IN_CLF = RaisingStep(index=2, step="Clf", algorithm="Clf")
_IN_SCALER = RaisingStep(index=1, step="Scaler", algorithm="Scaler")
_IN_HOST = RaisingStep(index=0, step="Host", algorithm="Host")
_IN_INNER = RaisingStep(index=0, step="Host", algorithm="InnerStem")
_IN_SIBLING = RaisingStep(index=0, step="Host", algorithm="SiblingTokenizer")


def _mixed_failures() -> tuple[PipelineEvidence, ...]:
    return (
        _evidence("ok", generation=4),
        _evidence("clf", status="ERROR", message="bad solver", raising=_IN_CLF),
        _evidence(
            "inner", status="OOM", message="Unable to allocate", raising=_IN_INNER
        ),
        _evidence("scaler", status="TIMEOUT", raising=_IN_SCALER),
        _evidence("host", status="ERROR", message="host failed", raising=_IN_HOST),
        _evidence("unknown", status="CRASH", raising=None),
        _evidence("old", status="ERROR", message="old run"),
    )


def _cluster(*algorithm_ids: str) -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="seq_of_document_to_matrix_continuous_dense",
        normalized_input_types=("seq_of_document",),
        normalized_output_type="matrix_continuous_dense",
        algorithm_ids=algorithm_ids,
        reachable_from_root=True,
        can_reach_end=False,
        min_depth_from_root=1,
        min_depth_to_end=1,
    )


def _summaries(
    window: tuple[PipelineEvidence, ...], *algorithm_ids: str
) -> dict[str, dict[str, object]]:
    return {
        str(summary["algorithm_id"]): summary
        for summary in build_algorithm_summaries(
            evidence_window=window,
            cluster=_cluster(*algorithm_ids),
            exclude_inactive_nested=True,
            attribute_failures=True,
        )
    }


def _algorithm_failure_text(
    summary: dict[str, object], algorithm_id: str
) -> str | None:
    return render_failure_attribution_text(
        summary["failure_attribution"],
        own_label="this algorithm's step",
        self_algorithm=algorithm_id,
    )


# ---- Projection ----


def test_algorithm_summaries_bucket_failures_by_raising_step(registry: None) -> None:
    summaries = _summaries(_mixed_failures(), "Clf", "Host", "InnerStem")

    assert summaries["Clf"]["failure_attribution"] == {
        "own": [{"status": "ERROR", "algorithm": "Clf", "count": 1}],
        "host": [],
        "other": [
            {"status": "ERROR", "algorithm": "Host", "count": 1},
            {"status": "OOM", "algorithm": "InnerStem", "count": 1},
            {"status": "TIMEOUT", "algorithm": "Scaler", "count": 1},
        ],
        "unknown": {"CRASH": 1},
        "not_recorded": {"ERROR": 1},
    }
    host_own = summaries["Host"]["failure_attribution"]
    assert isinstance(host_own, dict)
    # Everything raised inside a top-level step is the step's own failure.
    assert host_own["own"] == [
        {"status": "ERROR", "algorithm": "Host", "count": 1},
        {"status": "OOM", "algorithm": "InnerStem", "count": 1},
    ]
    assert host_own["host"] == []
    # A nested component owns only what it raised; the rest of its host step is "host".
    inner = summaries["InnerStem"]["failure_attribution"]
    assert isinstance(inner, dict)
    assert inner["own"] == [{"status": "OOM", "algorithm": "InnerStem", "count": 1}]
    assert inner["host"] == [{"status": "ERROR", "algorithm": "Host", "count": 1}]
    assert inner["other"] == [
        {"status": "ERROR", "algorithm": "Clf", "count": 1},
        {"status": "TIMEOUT", "algorithm": "Scaler", "count": 1},
    ]


def test_algorithm_failure_pattern_lines(registry: None) -> None:
    summaries = _summaries(_mixed_failures(), "Clf", "Host", "InnerStem")
    unattributed = (
        " | raising step unknown: CRASH 1 | raising step not recorded: ERROR 1"
    )

    assert _algorithm_failure_text(summaries["Clf"], "Clf") == (
        "raised in this algorithm's step: ERROR 1 | raised in another step: "
        "ERROR 1 (Host), OOM 1 (InnerStem), TIMEOUT 1 (Scaler)" + unattributed
    )
    assert _algorithm_failure_text(summaries["Host"], "Host") == (
        "raised in this algorithm's step: ERROR 1, OOM 1 (in nested InnerStem) | "
        "raised in another step: ERROR 1 (Clf), TIMEOUT 1 (Scaler)" + unattributed
    )
    assert _algorithm_failure_text(summaries["InnerStem"], "InnerStem") == (
        "raised in this algorithm's step: OOM 1 | raised in host step: ERROR 1 (Host) | "
        "raised in another step: ERROR 1 (Clf), TIMEOUT 1 (Scaler)" + unattributed
    )


def test_nested_component_is_not_charged_with_its_host_step_failures(
    registry: None,
) -> None:
    window = (
        # A sibling component nested in the same host step raised.
        _evidence("sibling", status="ERROR", raising=_IN_SIBLING),
        # A limit stopped the worker while the host step ran: only the step is known.
        _evidence("limit", status="TIMEOUT", raising=_IN_HOST),
        _evidence("inner", status="OOM", raising=_IN_INNER),
    )

    summaries = _summaries(window, "Host", "InnerStem")
    digest = build_cluster_digest(
        evidence_window=window, clusters=(_cluster("InnerStem"),)
    )

    assert _algorithm_failure_text(summaries["InnerStem"], "InnerStem") == (
        "raised in this algorithm's step: OOM 1 | "
        "raised in host step: ERROR 1 (SiblingTokenizer), TIMEOUT 1 (Host)"
    )
    assert _algorithm_failure_text(summaries["Host"], "Host") == (
        "raised in this algorithm's step: ERROR 1 (in nested SiblingTokenizer), "
        "OOM 1 (in nested InnerStem), TIMEOUT 1"
    )
    clusters = digest["clusters"]
    assert isinstance(clusters, list)
    assert render_failure_attribution_text(
        clusters[0]["failure_attribution"],
        own_label="this cluster's steps",
        self_algorithm=None,
    ) == (
        "raised in this cluster's steps: OOM 1 (InnerStem) | "
        "raised in host step: ERROR 1 (SiblingTokenizer), TIMEOUT 1 (Host)"
    )


def test_failure_attribution_segments_count_entries_beyond_the_limit(
    registry: None,
) -> None:
    other = [
        {"status": "ERROR", "algorithm": f"Step{index}", "count": 1}
        for index in range(7)
    ]

    text = render_failure_attribution_text(
        {"own": [], "host": [], "other": other, "unknown": {}, "not_recorded": {}},
        own_label="this algorithm's step",
        self_algorithm="Clf",
    )

    assert text == (
        "raised in this algorithm's step: none | raised in another step: "
        "ERROR 1 (Step0), ERROR 1 (Step1), ERROR 1 (Step2), ERROR 1 (Step3), "
        "ERROR 1 (Step4), +2 more"
    )


def test_failure_pattern_for_stored_runs_and_other_steps_only(registry: None) -> None:
    stored = _summaries(
        (_evidence("old", status="OOM", message="Unable to allocate"),), "Clf"
    )
    elsewhere = _summaries(
        (_evidence("inner", status="OOM", raising=_IN_INNER),), "Clf"
    )
    clean = _summaries((_evidence("ok"),), "Clf")

    assert _algorithm_failure_text(stored["Clf"], "Clf") == (
        "raising step not recorded: OOM 1"
    )
    assert _algorithm_failure_text(elsewhere["Clf"], "Clf") == (
        "raised in this algorithm's step: none | "
        "raised in another step: OOM 1 (InnerStem)"
    )
    assert _algorithm_failure_text(clean["Clf"], "Clf") is None


def test_gated_off_component_is_not_charged_with_host_failures(registry: None) -> None:
    gated_off = replace(
        _evidence("host", status="ERROR", raising=_IN_HOST),
        pipeline_json=_pipeline_json(use_inner=False),
    )

    summaries = _summaries((gated_off,), "Host", "InnerStem")

    assert summaries["InnerStem"]["failures"] == 0
    assert _algorithm_failure_text(summaries["InnerStem"], "InnerStem") is None
    assert _algorithm_failure_text(summaries["Host"], "Host") == (
        "raised in this algorithm's step: ERROR 1"
    )


def test_attribution_is_opt_in_and_rejects_malformed_records(registry: None) -> None:
    window = _mixed_failures()
    cluster = _cluster("Clf")
    (plain,) = build_algorithm_summaries(evidence_window=window, cluster=cluster)

    assert "failure_attribution" not in plain
    traces = plain["outcome_traces"]
    assert isinstance(traces, tuple)
    assert all("raising" not in trace for trace in traces)

    partial = replace(
        _evidence("partial", status="ERROR"),
        custom={"epsilon_greed": False, "raising_step": "Clf"},
    )
    # Without attribution (single-chunk), the record is never read.
    build_algorithm_summaries(evidence_window=(partial,), cluster=cluster)
    with pytest.raises(ValueError, match="raising-step"):
        build_algorithm_summaries(
            evidence_window=(partial,), cluster=cluster, attribute_failures=True
        )


# ---- Stage 1 ----


def _stage1_window() -> tuple[PipelineEvidence, ...]:
    return (
        _evidence("ok", generation=5),
        _evidence(
            "oom-old",
            status="OOM",
            generation=4,
            message="Unable to allocate 339. GiB for an array with shape (43420, 1048576)",
            raising=_IN_INNER,
        ),
        _evidence(
            "oom-new",
            status="OOM",
            generation=5,
            message="Unable to allocate 892. GiB for an array with shape (67349, 1048576)",
            raising=_IN_INNER,
        ),
        _evidence(
            "clf",
            status="ERROR",
            message="Solver lbfgs supports only dual=False, got dual=True",
            raising=_IN_CLF,
        ),
        _evidence(
            "timeout",
            status="TIMEOUT",
            message="Timeout after 1800.0 seconds.",
            raising=None,
        ),
        _evidence("old", status="ERROR", generation=4, message="stored run"),
    )


def _cluster_card(window: tuple[PipelineEvidence, ...]) -> str:
    cluster = _cluster("Host")
    digest = build_cluster_digest(evidence_window=window, clusters=(cluster,))
    return render_cluster_cards_text(
        ClusterInventorySurface(
            run_id="run-1", generation=6, clusters=(cluster,), max_focused_clusters=1
        ),
        semantic_type_glossary={},
        cluster_digest=digest,
    )


def test_cluster_card_renders_failures_and_top_message(registry: None) -> None:
    lines = _cluster_card(_stage1_window()).splitlines()

    start = lines.index(
        "Failures (gens 4–5): raised in this cluster's steps: OOM 2 (InnerStem) | "
        "raised in another step: ERROR 1 (Clf) | raising step unknown: TIMEOUT 1 | "
        "raising step not recorded: ERROR 1"
    )
    assert lines[start + 1 :] == [
        "Top failure message (gens 4–5): OOM 2, raised in InnerStem inside Host: "
        "Unable to allocate 892. GiB for an array with shape (67349, 1048576)",
    ]
    assert not any(line.startswith("Top failure modes") for line in lines)


def test_cluster_card_without_failures_has_no_failure_lines(registry: None) -> None:
    card = _cluster_card((_evidence("ok"),))
    empty = _cluster_card(())

    for rendered in (card, empty):
        assert "Failures" not in rendered
        assert "Top failure message" not in rendered


def test_cluster_digest_records_window_span_and_rejects_missing_span(
    registry: None,
) -> None:
    cluster = _cluster("Host")
    digest = build_cluster_digest(evidence_window=_stage1_window(), clusters=(cluster,))
    empty = build_cluster_digest(evidence_window=(), clusters=(cluster,))

    assert read_generation_span(digest, "window_generations") == (4, 5)
    assert read_generation_span(
        {"window_generations": [4, 5]}, "window_generations"
    ) == (
        4,
        5,
    )
    assert read_generation_span(empty, "window_generations") is None
    with pytest.raises(ValueError, match="window_generations"):
        render_cluster_cards_text(
            ClusterInventorySurface(
                run_id="run-1",
                generation=6,
                clusters=(cluster,),
                max_focused_clusters=1,
            ),
            semantic_type_glossary={},
            cluster_digest={"clusters": digest["clusters"]},
        )
    with pytest.raises(ValueError, match="ordered generation pair"):
        read_generation_span({"window_generations": [5, 4]}, "window_generations")


def test_failure_message_line_rejects_malformed_entries() -> None:
    assert render_top_failure_message_line((), scope="gen 1") is None
    with pytest.raises(ValueError):
        render_top_failure_message_line(
            [{"status": "OOM", "count": 1, "raising": {"status": "raised"}}],
            scope="gen 1",
        )
    with pytest.raises(ValueError):
        render_failure_attribution_text(
            None, own_label="this cluster's steps", self_algorithm=None
        )


# ---- Trace lines ----


def _failure_trace(
    *,
    raising: dict[str, object],
    status: str = "OOM",
    error_type: str | None = None,
    message: str | None = "Unable to allocate 339. GiB",
) -> dict[str, object]:
    return {
        "generation": 3,
        "status": status,
        "fitness": [],
        "pipeline_repr": "Host -> Scaler -> Clf",
        "pipeline_json": _pipeline_json(),
        "error_type": error_type or status,
        "error_message": message,
        "raising": raising,
    }


_RAISED_IN_INNER = {
    "status": "raised",
    "index": 0,
    "step": "Host",
    "algorithm": "InnerStem",
}
_RAISED_IN_CLF = {"status": "raised", "index": 2, "step": "Clf", "algorithm": "Clf"}


def test_stage2_failure_trace_names_the_raising_step(registry: None) -> None:
    window = (
        _evidence("ok", generation=4),
        _evidence(
            "inner", status="OOM", message="Unable to allocate", raising=_IN_INNER
        ),
    )
    traces = _summaries(window, "Clf")["Clf"]["outcome_traces"]
    assert isinstance(traces, tuple)

    assert [
        render_hierarchical_trace_line(trace, owner="Clf", local_view="stage2")
        for trace in traces
    ] == [
        "gen 5: failure (OOM, raised in InnerStem inside Host: Unable to allocate), "
        "pipeline=Clf(alpha=0.5)",
        "gen 4: success, fitness=0.800, pipeline=Clf(alpha=0.5)",
    ]


def test_stage3_failure_trace_expands_owner_and_raising_steps(registry: None) -> None:
    trace = _failure_trace(raising=_RAISED_IN_INNER)

    assert render_hierarchical_trace_line(trace, owner="Clf", local_view="stage3") == (
        "gen 3: failure (OOM, raised in InnerStem inside Host: Unable to allocate 339. "
        "GiB), pipeline=Host(inner=InnerStem(), use_inner=true) -> Scaler(...) -> "
        "Clf(alpha=0.5)"
    )
    # A nested owner's step is its host step.
    assert render_hierarchical_trace_line(
        _failure_trace(raising=_RAISED_IN_CLF, status="ERROR", message=None),
        owner="InnerStem",
        local_view="stage3",
    ) == (
        "gen 3: failure (ERROR, raised in Clf), pipeline=Host(inner=InnerStem(), "
        "use_inner=true) -> Scaler(...) -> Clf(alpha=0.5)"
    )
    assert render_hierarchical_trace_line(
        _failure_trace(raising={"status": "not_recorded"}),
        owner="Scaler",
        local_view="stage3",
    ) == (
        "gen 3: failure (OOM, raising step not recorded: Unable to allocate 339. GiB), "
        "pipeline=Host(...) -> Scaler(with_mean=true) -> Clf(...)"
    )


def test_trace_line_keeps_error_type_that_differs_from_status() -> None:
    trace = _failure_trace(
        raising={"status": "unknown"},
        status="REJECTED",
        error_type="ValueError",
        message="no production",
    )
    trace["pipeline_json"] = {"algorithms": []}

    assert render_hierarchical_trace_line(trace, owner="Clf", local_view="stage3") == (
        "gen 3: failure (REJECTED, raising step unknown: ValueError: no production), "
        "pipeline=Host -> Scaler -> Clf"
    )


@pytest.mark.parametrize("local_view", ["stage2", "stage3"])
def test_success_trace_matches_shared_renderer(registry: None, local_view: str) -> None:
    trace: dict[str, object] = {
        "generation": 4,
        "status": "SUCCESS",
        "fitness": [0.87],
        "pipeline_repr": "unused",
        "pipeline_json": _pipeline_json(),
        "raising": None,
    }

    assert render_hierarchical_trace_line(
        trace, owner="Clf", local_view=local_view  # type: ignore[arg-type]
    ) == render_pipeline_trace_line(trace, owner="Clf", local_view=local_view)


def test_failure_trace_requires_a_valid_raising_payload(registry: None) -> None:
    trace = _failure_trace(raising=_RAISED_IN_CLF)
    del trace["raising"]
    with pytest.raises(ValueError, match="attribute_failures=True"):
        render_hierarchical_trace_line(trace, owner="Clf", local_view="stage2")
    with pytest.raises(ValueError, match="Malformed raising-step payload"):
        render_hierarchical_trace_line(
            _failure_trace(raising={"status": "raised", "index": 0}),
            owner="Clf",
            local_view="stage2",
        )


# ---- Single-chunk byte identity and wording ----


def test_shared_trace_renderer_ignores_raising_payload(registry: None) -> None:
    with_raising = _failure_trace(raising=_RAISED_IN_INNER)
    without = {key: value for key, value in with_raising.items() if key != "raising"}

    assert render_pipeline_trace_line(with_raising) == render_pipeline_trace_line(
        without
    )


def test_shared_projections_are_unchanged_by_raising_records(registry: None) -> None:
    recorded = _mixed_failures()
    stripped = tuple(
        replace(evidence, custom={"epsilon_greed": False}) for evidence in recorded
    )
    cluster = _cluster("Clf", "Host")

    assert build_algorithm_summaries(
        evidence_window=recorded, cluster=cluster
    ) == build_algorithm_summaries(evidence_window=stripped, cluster=cluster)


def test_rendered_failure_text_never_says_caused_by(registry: None) -> None:
    summaries = _summaries(_mixed_failures(), "Clf", "Host", "InnerStem")
    rendered = [_cluster_card(_stage1_window())]
    for algorithm_id, summary in summaries.items():
        rendered.append(str(_algorithm_failure_text(summary, algorithm_id)))
        traces = summary["outcome_traces"]
        assert isinstance(traces, tuple)
        for view in ("stage2", "stage3"):
            rendered.extend(
                render_hierarchical_trace_line(
                    trace, owner=algorithm_id, local_view=view  # type: ignore[arg-type]
                )
                for trace in traces
            )

    assert all("caused by" not in text for text in rendered)
