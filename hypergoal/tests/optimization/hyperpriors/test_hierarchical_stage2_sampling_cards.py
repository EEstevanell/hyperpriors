"""Stage-2 sampling line, search history and scopes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import BooleanValue, ContinuousValue, select_algorithm
from hypergoal.core.registry._testing import isolated_registry
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import ExecutionStatusStr, PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    CategoricalBounds,
    CategoricalTarget,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    GenerationEvaluationCounts,
    build_algorithm_summaries,
    count_evaluations_by_generation,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    build_algorithm_assessment_surface,
    render_algorithm_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    AlgorithmOddsRequest,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    NestedSelectorRef,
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
    "hypergoal.tests.optimization.hyperpriors.test_hierarchical_stage2_sampling_cards"
)
_RETIRED_CARD_LINES = (
    "Cluster-conditional",
    "Expected cluster-local",
    "Global catalog share",
    "Nested selector exposure",
    "Parent selector probabilities",
    "Mixed route exposure",
    "Pattern note",
    "Pipeline-conditioned history",
    "% share",
    "no intervention",
)


class CardStem(AlgorithmBase):
    def run(self, x: Word) -> Stem:
        return x


class CardHost(AlgorithmBase):
    def __init__(
        self,
        inner: select_algorithm(Word, Stem, active_when="use_inner"),
        use_inner: BooleanValue() = True,
    ) -> None:
        self.inner = inner
        self.use_inner = use_inner

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class CardClf(AlgorithmBase):
    def __init__(self, alpha: ContinuousValue(0.0, 1.0) = 0.5) -> None:
        self.alpha = alpha

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        return y


class CardOther(AlgorithmBase):
    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        return y


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    with isolated_registry(CardStem, CardHost, CardClf, CardOther):
        yield


def _evidence(
    evaluation_id: str,
    *,
    generation: int,
    classifier: str = "CardClf",
    use_inner: bool = True,
    status: ExecutionStatusStr = "SUCCESS",
    fitness: float = 0.8,
) -> PipelineEvidence:
    steps: tuple[tuple[str, dict[str, JsonValue]], ...] = (
        (
            "CardHost",
            {
                "inner": {"algorithm": f"{_MODULE}.CardStem", "params": {}},
                "use_inner": use_inner,
            },
        ),
        (classifier, {}),
    )
    is_success = status == "SUCCESS"
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr=f"CardHost -> {classifier}",
        pipeline_json={
            "algorithms": [
                {"name": name, "module": _MODULE, "params": params}
                for name, params in steps
            ]
        },
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace={},
        status=status,
        fitness=(fitness,) if is_success else None,
        error_type=None if is_success else status,
        error_message=None if is_success else "failed",
    )


def _window(
    *, clf_by_generation: dict[int, int], population: int = 20
) -> tuple[PipelineEvidence, ...]:
    """Per generation, CardClf in the given number of evaluations; CardOther in rest."""

    return tuple(
        _evidence(
            f"g{generation}-e{index}",
            generation=generation,
            classifier="CardClf" if index < clf_count else "CardOther",
            fitness=0.7 + index / 100,
        )
        for generation, clf_count in clf_by_generation.items()
        for index in range(population)
    )


def _cluster(*algorithm_ids: str) -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="classifiers",
        normalized_input_types=("matrix_continuous_dense",),
        normalized_output_type="vector_categorical",
        algorithm_ids=algorithm_ids,
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=1,
        min_depth_to_end=0,
    )


def _surface(*targets: CategoricalTarget) -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-1",
        generation=5,
        created_at_utc="2026-10-21T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=targets,
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def _global_algorithm_target(*labels: str) -> CategoricalTarget:
    return CategoricalTarget(
        chunk_id="tier1.global",
        target="__ALGORITHM_GLOBAL__",
        target_family="algorithm_global",
        kind="categorical",
        n_options=len(labels),
        option_catalog=tuple(
            OptionCatalogEntry(option_idx=index, label=label)
            for index, label in enumerate(labels)
        ),
        ordering=TargetOrdering(catalog_ordering="test", notes="test"),
        bounds=CategoricalBounds(),
    )


def _render(
    *algorithm_ids: str,
    window: tuple[PipelineEvidence, ...],
    all_evidence: tuple[PipelineEvidence, ...] | None = None,
    requests: dict[str, tuple[AlgorithmOddsRequest, ...]] | None = None,
) -> str:
    cluster = _cluster(*algorithm_ids)
    return render_algorithm_cards_text(
        surface=build_algorithm_assessment_surface(
            cluster=cluster,
            full_surface=_surface(_global_algorithm_target(*algorithm_ids)),
        ),
        parameter_surface=_surface(),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=window,
            cluster=cluster,
            all_evidence=all_evidence,
            exclude_inactive_nested=True,
            attribute_failures=True,
        ),
        evaluation_counts=count_evaluations_by_generation(window),
        algorithm_odds_requests=requests,
    )


def _card(rendered: str, algorithm_id: str) -> str:
    return rendered.split(f"=== Algorithm: {algorithm_id} ===", maxsplit=1)[1].split(
        "=== Algorithm:", maxsplit=1
    )[0]


def test_count_evaluations_by_generation_counts_totals_and_active_presence() -> None:
    counts = count_evaluations_by_generation(
        (
            _evidence("a", generation=4, use_inner=False),
            _evidence("b", generation=3, use_inner=True),
            _evidence("c", generation=3, use_inner=False, classifier="CardOther"),
        )
    )

    assert list(counts) == [3, 4]
    assert counts[3] == GenerationEvaluationCounts(
        total=2,
        by_algorithm={"CardClf": 1, "CardHost": 2, "CardOther": 1, "CardStem": 1},
    )
    assert counts[4].total == 1
    assert counts[4].received("CardStem") == 0
    assert counts[4].received("CardClf") == 1


def test_algorithm_summaries_record_last_evaluated_generation() -> None:
    summaries = {
        summary["algorithm_id"]: summary
        for summary in build_algorithm_summaries(
            evidence_window=(_evidence("w", generation=4),),
            cluster=_cluster("CardClf", "CardOther"),
            all_evidence=(
                _evidence("old", generation=2),
                _evidence("w", generation=4),
            ),
        )
    }

    assert summaries["CardClf"]["last_evaluated_generation"] == 4
    assert summaries["CardOther"]["last_evaluated_generation"] is None


def test_sampling_now_reports_observed_window_share() -> None:
    window = _window(clf_by_generation={3: 15, 4: 16})

    rendered = _render(
        "CardClf",
        "CardOther",
        window=window,
        requests={
            "CardClf": (
                AlgorithmOddsRequest(generation=3, strength="strong", requested_odds=6),
            )
        },
    )

    card = _card(rendered, "CardClf")
    assert "Sampling now: in 31 of 40 evaluations in gens 3–4 (share 0.78)\n" in card
    assert (
        "Search history (gens 3–4):\n"
        "- gen 3: 15 of 20 evals | requested odds ×6 (strong) | best=0.840, "
        "mean=0.770\n"
        "- gen 4: 16 of 20 evals | no request | best=0.850, mean=0.775\n"
    ) in card
    assert "Sampling now: in 9 of 40 evaluations in gens 3–4 (share 0.23)" in rendered
    for retired in _RETIRED_CARD_LINES:
        assert retired not in rendered


def test_sampling_now_single_generation_window() -> None:
    rendered = _render("CardClf", window=_window(clf_by_generation={0: 5}))

    assert "Sampling now: in 5 of 20 evaluations in gen 0 (share 0.25)" in rendered
    assert "Search history (gen 0):\n- gen 0: 5 of 20 evals | no request" in rendered


def test_search_history_lists_generation_without_evaluations_without_metrics() -> None:
    window = _window(clf_by_generation={3: 20, 4: 19})

    card = _card(_render("CardOther", "CardClf", window=window), "CardOther")

    assert (
        "Search history (gens 3–4):\n"
        "- gen 3: 0 of 20 evals | no request\n"
        "- gen 4: 1 of 20 evals | no request | best=0.890, mean=0.890\n"
    ) in card


def test_search_history_without_window_evaluations_reports_last_run_generation() -> (
    None
):
    window = _window(clf_by_generation={3: 20, 4: 20})
    earlier = (
        _evidence("g2-a", generation=2, classifier="CardOther", fitness=0.716),
        _evidence("g2-b", generation=2, classifier="CardOther", fitness=0.6),
        _evidence("g2-c", generation=2, classifier="CardOther", status="TIMEOUT"),
        _evidence("g1-a", generation=1, classifier="CardOther", status="OOM"),
    )

    rendered = _render(
        "CardOther", "CardClf", window=window, all_evidence=(*earlier, *window)
    )

    card = _card(rendered, "CardOther")
    assert "Sampling now: in 0 of 40 evaluations in gens 3–4 (share 0.00)\n" in card
    assert (
        "Search history (gens 3–4):\n"
        "- no evaluations in gens 3–4; last evaluated in gen 2 "
        "(all gens: 4 evals, 2 ok, best=0.716)\n"
    ) in card
    assert "- gen 3:" not in card

    failed_only = _render(
        "CardOther",
        "CardClf",
        window=window,
        all_evidence=(earlier[-1], *window),
    )
    assert (
        "- no evaluations in gens 3–4; last evaluated in gen 1 "
        "(all gens: 1 evals, 0 ok, best=—)"
    ) in failed_only


def test_window_absence_line_keeps_requested_generations() -> None:
    window = _window(clf_by_generation={3: 20, 4: 20})
    earlier = (_evidence("g2", generation=2, classifier="CardOther"),)

    card = _card(
        _render(
            "CardOther",
            "CardClf",
            window=window,
            all_evidence=(*earlier, *window),
            requests={
                "CardOther": (
                    AlgorithmOddsRequest(
                        generation=4, strength="moderate", requested_odds=3
                    ),
                )
            },
        ),
        "CardOther",
    )

    assert (
        "Search history (gens 3–4):\n"
        "- gen 3: 0 of 20 evals | no request\n"
        "- gen 4: 0 of 20 evals | requested odds ×3 (moderate)\n"
        "- no evaluations in gens 3–4; last evaluated in gen 2 "
        "(all gens: 1 evals, 1 ok, best=0.800)\n"
    ) in card


def test_failure_pattern_and_traces_carry_all_gens_scope() -> None:
    window = _window(clf_by_generation={4: 20})
    earlier = (_evidence("g1", generation=1, status="ERROR"),)

    card = _card(
        _render("CardClf", window=window, all_evidence=(*earlier, *window)), "CardClf"
    )

    assert "Failure pattern (all gens):\n- raising step not recorded: ERROR 1\n" in card
    assert "Representative traces (examples from all gens, up to 5):\n" in card
    assert "- gen 1: failure (ERROR" in card


def test_compact_fallback_at_generation_zero_has_no_sampling_lines() -> None:
    rendered = _render("CardClf", "CardOther", window=())

    assert rendered == (
        "All algorithms in this cluster have 0 evaluations in all gens; there is no "
        "empirical differentiation yet.\n\n"
        "=== Algorithm: CardClf ===\n"
        "Visible Stage-3 parameters:\n"
        "- none visible\n\n"
        "=== Algorithm: CardOther ===\n"
        "Visible Stage-3 parameters:\n"
        "- none visible"
    )


def test_zero_evidence_group_in_mixed_cluster_shows_requests() -> None:
    window = _window(clf_by_generation={3: 20, 4: 20})

    rendered = _render(
        "CardClf",
        "CardStem",
        window=tuple(
            _evidence(item.evaluation_id, generation=item.generation, use_inner=False)
            for item in window
        ),
        requests={
            "CardStem": (
                AlgorithmOddsRequest(
                    generation=3, strength="moderate", requested_odds=3
                ),
            )
        },
    )

    assert rendered.startswith(
        "Algorithms with 0 evaluations in all gens:\n\n"
        "=== Algorithm: CardStem ===\n"
        "Search history (gens 3–4):\n"
        "- gen 3: 0 of 20 evals | requested odds ×3 (moderate)\n"
        "- gen 4: 0 of 20 evals | no request\n"
        "- no evaluations in gens 3–4; never evaluated\n"
        "Visible Stage-3 parameters:\n"
        "- none visible\n\n"
        "=== Algorithm: CardClf ===\n"
    )
    assert rendered.count("Sampling now:") == 1


def test_full_card_requires_window_counts() -> None:
    cluster = _cluster("CardClf")
    with pytest.raises(HierarchicalStageValidationError, match="window evidence"):
        render_algorithm_cards_text(
            surface={"algorithms": [{"algorithm_id": "CardClf"}]},
            parameter_surface=_surface(),
            algorithm_evidence=build_algorithm_summaries(
                evidence_window=(),
                cluster=cluster,
                all_evidence=(_evidence("old", generation=1),),
            ),
            evaluation_counts={},
        )


def test_trajectory_bin_disagreeing_with_window_counts_raises() -> None:
    window = _window(clf_by_generation={3: 5})
    with pytest.raises(HierarchicalStageValidationError, match="disagrees") as info:
        render_algorithm_cards_text(
            surface={"algorithms": [{"algorithm_id": "CardClf"}]},
            parameter_surface=_surface(),
            algorithm_evidence=build_algorithm_summaries(
                evidence_window=window, cluster=_cluster("CardClf")
            ),
            evaluation_counts=count_evaluations_by_generation(window[:3]),
        )
    assert info.value.details["bin_evaluations"] == 5


def test_request_outside_window_raises() -> None:
    with pytest.raises(HierarchicalStageValidationError, match="unique per window"):
        _render(
            "CardClf",
            window=_window(clf_by_generation={3: 5}),
            requests={
                "CardClf": (
                    AlgorithmOddsRequest(
                        generation=2, strength="weak", requested_odds=1.5
                    ),
                )
            },
        )


def test_cluster_algorithm_without_summary_raises() -> None:
    with pytest.raises(HierarchicalStageValidationError, match="no evidence summary"):
        render_algorithm_cards_text(
            surface={"algorithms": [{"algorithm_id": "CardClf"}]},
            parameter_surface=_surface(),
            algorithm_evidence=(),
            evaluation_counts={},
        )


def test_absence_line_requires_last_evaluated_generation() -> None:
    with pytest.raises(HierarchicalStageValidationError, match="last evaluated"):
        render_algorithm_cards_text(
            surface={"algorithms": [{"algorithm_id": "CardClf"}]},
            parameter_surface=_surface(),
            algorithm_evidence=({"algorithm_id": "CardClf", "evaluations": 2},),
            evaluation_counts={
                4: GenerationEvaluationCounts(total=20, by_algorithm={})
            },
        )


def test_algorithm_assessment_surface_lists_cluster_algorithms_only() -> None:
    surface = build_algorithm_assessment_surface(
        cluster=_cluster("CardOther", "CardClf"),
        full_surface=_surface(_global_algorithm_target("CardClf", "CardOther")),
    )

    assert surface == {
        "cluster_id": "classifiers",
        "local_input_signature": "matrix_continuous_dense",
        "algorithms": [{"algorithm_id": "CardClf"}, {"algorithm_id": "CardOther"}],
    }
    with pytest.raises(HierarchicalStageValidationError, match="global algorithm"):
        build_algorithm_assessment_surface(
            cluster=_cluster("CardClf", "Missing"),
            full_surface=_surface(_global_algorithm_target("CardClf")),
        )


def test_nested_cluster_cards_state_position_and_mark_requests_without_effect() -> (
    None
):
    window = (
        _evidence("g4-on", generation=4),
        _evidence("g4-off", generation=4, use_inner=False),
    )
    cluster = replace(
        _cluster("CardStem"),
        cluster_id="word_to_stem",
        nested_selectors=(NestedSelectorRef("CardHost", "inner", "use_inner"),),
    )

    rendered = render_algorithm_cards_text(
        surface=build_algorithm_assessment_surface(
            cluster=cluster,
            full_surface=_surface(_global_algorithm_target("CardStem")),
        ),
        parameter_surface=_surface(),
        algorithm_evidence=build_algorithm_summaries(
            evidence_window=window,
            cluster=cluster,
            exclude_inactive_nested=True,
            attribute_failures=True,
        ),
        evaluation_counts=count_evaluations_by_generation(window),
        algorithm_odds_requests={
            "CardStem": (
                AlgorithmOddsRequest(
                    generation=4, strength="strong", requested_odds=6.0
                ),
            )
        },
        cluster=cluster,
    )

    assert rendered.startswith(
        "Position: nested — sampled only as an internal component of CardHost "
        "(via inner; active only when use_inner=true)\n\n=== Algorithm: CardStem ==="
    )
    assert (
        "- gen 4: 1 of 2 evals | requested odds ×6 (strong), no effect on nested "
        "selection | best=0.800, mean=0.800"
    ) in _card(rendered, "CardStem")
