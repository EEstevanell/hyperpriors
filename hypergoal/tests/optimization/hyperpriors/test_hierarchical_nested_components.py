"""Nested-component placement, gating and generation-range helpers."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import (
    BooleanValue,
    DiscreteValue,
    build_prefix_graph,
    generate_cfg,
    select_algorithm,
    selector_gates,
)
from hypergoal.core.grammar.cfg import OneOf
from hypergoal.core.registry._testing import isolated_registry
from hypergoal.observability.events import JsonValue
from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    BooleanBounds,
    BooleanTarget,
    CategoricalBounds,
    CategoricalTarget,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.cluster_inventory import (
    build_cluster_inventory_surface,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    active_algorithms_in_pipeline_evidence,
    algorithms_in_pipeline_evidence,
    build_algorithm_summaries,
    build_cluster_digest,
    build_parameter_evidence_projection,
    format_generation_range,
    generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.nested_components import (
    NestedComponentPlacement,
    nested_activity,
    nested_component_placements,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalHyperpriorError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.cluster_assessment import (
    cluster_inventory_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    render_pipeline_trace_line,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
    NestedSelectorRef,
)
from hypergoal.optimization.sampling.trace import TraceEvent, encode_trace_events
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    Seq,
    Stem,
    Target,
    VectorCategorical,
    Word,
)

_MODULE = "hypergoal.tests.optimization.hyperpriors.test_hierarchical_nested_components"


class InnerStemA(AlgorithmBase):
    def __init__(self, strength: BooleanValue() = True) -> None:
        self.strength = strength

    def run(self, x: Word) -> Stem:
        return x


class InnerStemB(AlgorithmBase):
    def run(self, x: Word) -> Stem:
        return x


class GatedHost(AlgorithmBase):
    def __init__(
        self,
        inner: select_algorithm(Word, Stem, active_when="use_inner"),
        use_inner: BooleanValue() = True,
    ) -> None:
        self.inner = inner
        self.use_inner = use_inner

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class PlainHost(AlgorithmBase):
    def __init__(self, inner: select_algorithm(Word, Stem)) -> None:
        self.inner = inner

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class MissingGateHost(AlgorithmBase):
    def __init__(
        self, inner: select_algorithm(Word, Stem, active_when="use_inner")
    ) -> None:
        self.inner = inner

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class NumericGateHost(AlgorithmBase):
    def __init__(
        self,
        inner: select_algorithm(Word, Stem, active_when="depth"),
        depth: DiscreteValue(1, 3) = 1,
    ) -> None:
        self.inner = inner
        self.depth = depth

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class Clf(AlgorithmBase):
    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        return y


@pytest.fixture()
def nested_registry() -> Iterator[None]:
    with isolated_registry(InnerStemA, InnerStemB, GatedHost, PlainHost, Clf):
        yield


def _component(name: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {"algorithm": f"{_MODULE}.{name}", "params": dict(params)}


def _host_step(
    *, use_inner: JsonValue, inner: str = "InnerStemA", host: str = "GatedHost"
) -> tuple[str, dict[str, JsonValue]]:
    return (
        host,
        {"inner": _component(inner, strength=True), "use_inner": use_inner},
    )


def _pipeline_json(*steps: tuple[str, dict[str, JsonValue]]) -> dict[str, object]:
    return {
        "algorithms": [
            {"name": name, "module": _MODULE, "params": params}
            for name, params in steps
        ]
    }


def _evidence(
    *,
    evaluation_id: str,
    pipeline_json: dict[str, object],
    generation: int = 1,
    fitness: float = 0.8,
    trace_events: list[TraceEvent] | None = None,
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr="GatedHost -> Clf",
        pipeline_json=pipeline_json,
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace=encode_trace_events(trace_events or []),
        status="SUCCESS",
        fitness=(fitness,),
    )


def _gated_evidence(
    *, evaluation_id: str, use_inner: bool, inner: str = "InnerStemA", fitness: float
) -> PipelineEvidence:
    return _evidence(
        evaluation_id=evaluation_id,
        pipeline_json=_pipeline_json(
            _host_step(use_inner=use_inner, inner=inner), ("Clf", {})
        ),
        fitness=fitness,
        trace_events=[
            TraceEvent(
                method="categorical",
                handle="GatedHost_inner",
                value=0 if inner == "InnerStemA" else 1,
                label=f"Symbol(name='{inner}')",
            ),
            TraceEvent(method="boolean", handle=f"{inner}_strength", value=True),
            TraceEvent(method="boolean", handle="GatedHost_use_inner", value=use_inner),
        ],
    )


def _word_to_stem_cluster() -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="word_to_stem",
        normalized_input_types=("word",),
        normalized_output_type="stem",
        algorithm_ids=("InnerStemA", "InnerStemB"),
        reachable_from_root=False,
        can_reach_end=False,
        min_depth_from_root=None,
        min_depth_to_end=None,
        nested_selectors=(NestedSelectorRef("GatedHost", "inner", "use_inner"),),
    )


def _trace(pipeline_json: dict[str, object]) -> dict[str, object]:
    return {
        "generation": 2,
        "status": "SUCCESS",
        "fitness": [0.75],
        "pipeline_repr": "unused",
        "pipeline_json": pipeline_json,
    }


# ---- Declarative gate (core grammar) ----


def test_select_algorithm_records_gate_and_selector_gates_reads_it() -> None:
    selection = select_algorithm(Word, Stem, active_when="use_inner")

    assert selection.active_when == "use_inner"
    assert select_algorithm(Word, Stem).active_when is None
    assert dict(selector_gates(GatedHost)) == {"inner": "use_inner"}
    assert dict(selector_gates(PlainHost)) == {}


@pytest.mark.parametrize("gate", ["", "use inner", "1flag"])
def test_select_algorithm_rejects_gate_that_is_not_an_identifier(gate: str) -> None:
    with pytest.raises(ValueError, match="active_when"):
        select_algorithm(Word, Stem, active_when=gate)


@pytest.mark.parametrize("host", [MissingGateHost, NumericGateHost])
def test_gate_must_name_a_boolean_constructor_parameter(host: type) -> None:
    with pytest.raises(TypeError, match="not a BooleanValue constructor parameter"):
        selector_gates(host)
    with pytest.raises(TypeError, match="not a BooleanValue constructor parameter"):
        generate_cfg(host, registry=[InnerStemA, InnerStemB, host])


def test_gate_is_metadata_only_for_the_grammar() -> None:
    gated = generate_cfg(GatedHost, registry=[InnerStemA, InnerStemB, GatedHost])
    plain = generate_cfg(PlainHost, registry=[InnerStemA, InnerStemB, PlainHost])

    productions = gated.productions_by_name()
    selector = productions["GatedHost_inner"]
    assert isinstance(selector, OneOf)
    assert [option.name for option in selector.options] == ["InnerStemA", "InnerStemB"]
    assert "GatedHost_use_inner" in productions
    plain_selector = plain.productions_by_name()["PlainHost_inner"]
    assert isinstance(plain_selector, OneOf)
    assert plain_selector.options == selector.options


def test_text_preprocessing_host_declares_its_gates() -> None:
    manual = pytest.importorskip("hypergoal_sklearn._manual")

    assert dict(selector_gates(manual.NltkPreprocessedVectorizer)) == {
        "inner_normalizer": "use_normalizer",
        "inner_stopwords": "remove_stopwords",
    }


# ---- Placement and activity ----


def test_nested_placements_record_host_step_and_gate_state(
    nested_registry: None,
) -> None:
    pipeline_json = _pipeline_json(_host_step(use_inner=False), ("Clf", {}))

    assert nested_component_placements(pipeline_json) == (
        NestedComponentPlacement(
            component_id="InnerStemA",
            component_params={"strength": True},
            host_id="GatedHost",
            host_step_index=0,
            selector="inner",
            gate="use_inner",
            gate_open=False,
            active=False,
        ),
    )
    activity = nested_activity(pipeline_json)
    assert activity.inactive_component_ids == frozenset({"InnerStemA"})
    assert activity.inactive_selector_handles == frozenset({"GatedHost_inner"})

    open_activity = nested_activity(
        _pipeline_json(_host_step(use_inner=True), ("Clf", {}))
    )
    assert open_activity.inactive_component_ids == frozenset()
    assert open_activity.inactive_selector_handles == frozenset()


def test_closed_gate_deactivates_components_nested_below_it(
    nested_registry: None,
) -> None:
    wrapper = {
        "algorithm": f"{_MODULE}.UnregisteredWrapper",
        "params": {"leaf": _component("InnerStemB")},
    }
    pipeline_json = _pipeline_json(
        ("GatedHost", {"inner": wrapper, "use_inner": False}), ("Clf", {})
    )

    placements = nested_component_placements(pipeline_json)

    leaf = next(p for p in placements if p.component_id == "InnerStemB")
    assert (leaf.host_id, leaf.gate, leaf.gate_open, leaf.active) == (
        "UnregisteredWrapper",
        None,
        True,
        False,
    )
    assert nested_activity(pipeline_json).inactive_component_ids == frozenset(
        {"UnregisteredWrapper", "InnerStemB"}
    )


def test_component_active_elsewhere_or_top_level_is_not_inactive(
    nested_registry: None,
) -> None:
    active_elsewhere = _pipeline_json(
        _host_step(use_inner=False),
        _host_step(use_inner=True),
        ("Clf", {}),
    )
    top_level = _pipeline_json(
        _host_step(use_inner=False, inner="Clf"),
        ("Clf", {}),
    )

    assert nested_activity(active_elsewhere).inactive_component_ids == frozenset()
    assert nested_activity(active_elsewhere).inactive_selector_handles == frozenset()
    assert nested_activity(top_level).inactive_component_ids == frozenset()


@pytest.mark.parametrize("pipeline_json", [{}, {"algorithms": "x"}, None])
def test_pipeline_without_recorded_steps_has_no_placements(
    pipeline_json: object,
) -> None:
    assert nested_component_placements(pipeline_json) == ()
    assert nested_activity(pipeline_json).inactive_component_ids == frozenset()


def test_unregistered_host_is_treated_as_ungated(nested_registry: None) -> None:
    pipeline_json = _pipeline_json(
        ("UnknownHost", {"inner": _component("InnerStemA"), "use_inner": False})
    )

    (placement,) = nested_component_placements(pipeline_json)

    assert (placement.gate, placement.gate_open, placement.active) == (
        None,
        True,
        True,
    )


@pytest.mark.parametrize("gate_value", ["false", None])
def test_missing_or_non_boolean_gate_value_raises(
    nested_registry: None, gate_value: JsonValue
) -> None:
    params: dict[str, JsonValue] = {"inner": _component("InnerStemA")}
    if gate_value is not None:
        params["use_inner"] = gate_value

    with pytest.raises(HierarchicalHyperpriorError) as excinfo:
        nested_component_placements(_pipeline_json(("GatedHost", params)))

    assert excinfo.value.details == {
        "host": "GatedHost",
        "selector": "inner",
        "gate": "use_inner",
        "value": gate_value,
    }


# ---- Presence and credit ----


def test_active_presence_excludes_gated_off_components_from_every_source(
    nested_registry: None,
) -> None:
    evidence = _gated_evidence(evaluation_id="off", use_inner=False, fitness=0.5)
    label_only = _evidence(
        evaluation_id="label-only",
        pipeline_json=_pipeline_json(
            ("GatedHost", {"inner": _component("InnerStemB"), "use_inner": False}),
            ("Clf", {}),
        ),
        trace_events=[
            TraceEvent(
                method="categorical",
                handle="GatedHost_inner",
                value=1,
                label="Symbol(name='InnerStemB')",
            ),
            TraceEvent(method="boolean", handle="InnerStemB_strength", value=True),
        ],
    )

    assert "InnerStemA" in algorithms_in_pipeline_evidence(evidence)
    assert active_algorithms_in_pipeline_evidence(evidence) == ("Clf", "GatedHost")
    assert "InnerStemB" in algorithms_in_pipeline_evidence(label_only)
    assert active_algorithms_in_pipeline_evidence(label_only) == ("Clf", "GatedHost")


def test_summaries_and_digest_credit_only_active_components(
    nested_registry: None,
) -> None:
    window = (
        _gated_evidence(evaluation_id="off", use_inner=False, fitness=0.5),
        _gated_evidence(
            evaluation_id="b-off", use_inner=False, inner="InnerStemB", fitness=0.4
        ),
        _gated_evidence(evaluation_id="on", use_inner=True, fitness=0.9),
    )
    cluster = _word_to_stem_cluster()

    active = {
        summary["algorithm_id"]: summary
        for summary in build_algorithm_summaries(
            evidence_window=window, cluster=cluster, exclude_inactive_nested=True
        )
    }
    legacy = {
        summary["algorithm_id"]: summary
        for summary in build_algorithm_summaries(
            evidence_window=window, cluster=cluster
        )
    }

    assert active["InnerStemA"]["evaluations"] == 1
    assert active["InnerStemA"]["mean_fitness"] == pytest.approx(0.9)
    assert active["InnerStemB"]["evaluations"] == 0
    assert legacy["InnerStemA"]["evaluations"] == 2
    assert legacy["InnerStemB"]["evaluations"] == 1

    (digest,) = build_cluster_digest(evidence_window=window, clusters=(cluster,))[
        "clusters"
    ]
    assert digest["evaluations"] == 1
    assert digest["algorithm_coverage_evaluated"] == 1


def test_parameter_projection_skips_gated_off_draws(nested_registry: None) -> None:
    surface = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="nested-gates",
        generation=2,
        created_at_utc="2026-10-21T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=(
            CategoricalTarget(
                chunk_id="chunk",
                target="GatedHost_inner",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="InnerStemA"),
                    OptionCatalogEntry(option_idx=1, label="InnerStemB"),
                ),
                ordering=TargetOrdering(catalog_ordering="test", notes="test"),
                bounds=CategoricalBounds(),
            ),
            BooleanTarget(
                chunk_id="chunk",
                target="InnerStemA_strength",
                kind="boolean",
                bounds=BooleanBounds(p_true_min=0.0, p_true_max=1.0),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )
    window = (
        _gated_evidence(evaluation_id="off", use_inner=False, fitness=0.5),
        _gated_evidence(evaluation_id="on", use_inner=True, fitness=0.9),
    )

    active = build_parameter_evidence_projection(
        evidence_window=window,
        surface=surface,
        eligible_algorithm_ids=("GatedHost", "InnerStemA"),
        exclude_inactive_nested=True,
    )
    legacy = build_parameter_evidence_projection(
        evidence_window=window,
        surface=surface,
        eligible_algorithm_ids=("GatedHost", "InnerStemA"),
    )

    assert active["target_counts"] == {"GatedHost_inner": 1, "InnerStemA_strength": 1}
    assert legacy["target_counts"] == {"GatedHost_inner": 2, "InnerStemA_strength": 2}
    by_algorithm = active["by_algorithm"]
    assert isinstance(by_algorithm, dict)
    assert by_algorithm["GatedHost"]["categorical_fitness"] == {
        "GatedHost_inner": {"InnerStemA": pytest.approx(0.9)}
    }
    assert len(by_algorithm["InnerStemA"]["outcome_traces"]) == 1


# ---- Owner trace views ----


def test_nested_owner_view_shows_host_slot_and_downstream_tail(
    nested_registry: None,
) -> None:
    host = _host_step(use_inner=True)
    three_steps = _trace(_pipeline_json(host, ("Scaler", {"k": 2}), ("Clf", {})))
    two_steps = _trace(_pipeline_json(host, ("Clf", {})))
    host_last = _trace(_pipeline_json(host))

    slot = "GatedHost[use_inner=true, inner=InnerStemA(strength=true)]"
    for view in ("stage2", "stage3"):
        assert render_pipeline_trace_line(
            three_steps, owner="InnerStemA", local_view=view
        ) == (f"gen 2: success, fitness=0.750, pipeline={slot} -> ... -> Clf")
        assert render_pipeline_trace_line(
            two_steps, owner="InnerStemA", local_view=view
        ).endswith(f"pipeline={slot} -> Clf")
        assert render_pipeline_trace_line(
            host_last, owner="InnerStemA", local_view=view
        ).endswith(f"pipeline={slot}")


def test_nested_owner_view_marks_closed_gate_and_prefers_active_slot(
    nested_registry: None,
) -> None:
    closed = _trace(_pipeline_json(_host_step(use_inner=False), ("Clf", {})))
    mixed = _trace(
        _pipeline_json(
            _host_step(use_inner=False), _host_step(use_inner=True), ("Clf", {})
        )
    )

    assert render_pipeline_trace_line(
        closed, owner="InnerStemA", local_view="stage2"
    ).endswith(
        "pipeline=GatedHost[use_inner=false, inner=InnerStemA (inactive: "
        "use_inner=false)] -> Clf"
    )
    assert render_pipeline_trace_line(
        mixed, owner="InnerStemA", local_view="stage2"
    ).endswith(
        "pipeline=GatedHost[use_inner=true, inner=InnerStemA(strength=true)] -> Clf"
    )


def test_host_and_downstream_owner_views_mark_gated_off_components(
    nested_registry: None,
) -> None:
    trace = _trace(_pipeline_json(_host_step(use_inner=False), ("Clf", {})))
    gated_host = (
        "GatedHost(inner=InnerStemA (inactive: use_inner=false), use_inner=false)"
    )

    assert render_pipeline_trace_line(
        trace, owner="GatedHost", local_view="stage2"
    ).endswith(f"pipeline={gated_host}")
    assert render_pipeline_trace_line(trace, owner="Clf", local_view="stage3").endswith(
        f"pipeline={gated_host} -> Clf()"
    )


def test_owner_view_never_substitutes_another_step(nested_registry: None) -> None:
    trace = _trace(_pipeline_json(_host_step(use_inner=True), ("Clf", {})))
    empty = {"generation": 2, "status": "SUCCESS", "fitness": [0.75]}

    for view in ("stage2", "stage3"):
        assert render_pipeline_trace_line(
            trace, owner="Absent", local_view=view
        ).endswith("pipeline=Absent step not found in recorded pipeline")
        assert render_pipeline_trace_line(
            empty, owner="Absent", local_view=view
        ).endswith("pipeline=pipeline unavailable")


def test_generic_trace_view_is_unchanged_by_gates(nested_registry: None) -> None:
    trace = _trace(_pipeline_json(_host_step(use_inner=False), ("Clf", {})))

    rendered = render_pipeline_trace_line(trace)

    assert rendered == (
        "gen 2: success, fitness=0.750, pipeline=GatedHost(inner=InnerStemA("
        "strength=true), use_inner=false) -> Clf()"
    )


# ---- Nested cluster position ----


def _inventory_for(host: type) -> ClusterInventorySurface:
    graph = build_prefix_graph(
        algorithms=[host, Clf],
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
        include_target=True,
    )
    return build_cluster_inventory_surface(
        graph=graph, run_id="nested", generation=0, max_focused_clusters=4
    )


def test_inventory_records_nested_cluster_host_selector_and_gate(
    nested_registry: None,
) -> None:
    surface = _inventory_for(GatedHost)
    clusters = surface.clusters
    nested = next(c for c in clusters if c.cluster_id == "word_to_stem")

    assert nested.algorithm_ids == ("InnerStemA", "InnerStemB")
    assert (nested.reachable_from_root, nested.can_reach_end) == (False, False)
    assert nested.nested_selectors == (
        NestedSelectorRef("GatedHost", "inner", "use_inner"),
    )
    assert all(c.nested_selectors == () for c in clusters if c is not nested)

    rendered = render_cluster_cards_text(
        surface,
        semantic_type_glossary={},
        cluster_digest={"window_generations": None, "clusters": []},
    )
    assert (
        "Position: nested — sampled only as an internal component of GatedHost "
        "(via inner; active only when use_inner=true)"
    ) in rendered
    assert "from_root=unknown" not in rendered

    payload = cluster_inventory_payload(surface)
    clusters_payload = payload["clusters"]
    assert isinstance(clusters_payload, list)
    nested_payload = next(
        c for c in clusters_payload if c["cluster_id"] == "word_to_stem"
    )
    assert nested_payload["nested_selectors"] == [
        {"host_algorithm_id": "GatedHost", "selector": "inner", "gate": "use_inner"}
    ]


def test_inventory_records_ungated_nested_selector(nested_registry: None) -> None:
    nested = next(
        c for c in _inventory_for(PlainHost).clusters if c.cluster_id == "word_to_stem"
    )

    assert nested.nested_selectors == (NestedSelectorRef("PlainHost", "inner", None),)


# ---- Generation ranges (shared helpers) ----


def test_generation_span_covers_first_and_last_generation() -> None:
    evidence = [
        _evidence(evaluation_id=str(g), pipeline_json={}, generation=g)
        for g in (4, 3, 5)
    ]

    assert generation_span(evidence) == (3, 5)
    assert generation_span(iter(evidence[:1])) == (4, 4)
    assert generation_span([]) is None


def test_format_generation_range() -> None:
    assert format_generation_range(None) == "no completed gens"
    assert format_generation_range((2, 2)) == "gen 2"
    assert format_generation_range((3, 4)) == "gens 3–4"
    with pytest.raises(ValueError, match="ordered"):
        format_generation_range((4, 3))
