"""Stage-3 parameter cards, value types, scopes and the response example."""

from __future__ import annotations

from collections.abc import Iterator
import logging

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import (
    BooleanValue,
    CategoricalValue,
    ContinuousValue,
    DiscreteValue,
    build_prefix_graph,
)
from hypergoal.core.grammar.prefix_graph import PrefixGraph
from hypergoal.core.registry._testing import isolated_registry
from hypergoal.optimization.evidence.types import ExecutionStatusStr, PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.prompts import load_prompt_bundle
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_parameter_evidence_projection,
    generation_span,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.parameter_refinement import (
    parse_parameter_refinement_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    build_full_hierarchical_surface,
    build_numeric_value_types,
    build_parameter_refinement_surface,
    render_parameter_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.builders import (
    NumericValueType,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    fmt_trace_number,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.trace import TraceEvent, encode_trace_events
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    Seq,
    Target,
    VectorCategorical,
)

_PROJECTION_LOGGER = (
    "hypergoal.optimization.hyperpriors.strategies.hierarchical.context."
    "evidence_projection"
)
_CLASSIFIER = "ProbeClassifier"
_VECTORIZER = "ProbeVectorizer"
_NO_PRIOR_EFFECTS = "No prior generation effects available."


class ProbeVectorizer(AlgorithmBase):
    def __init__(self, ngrams: DiscreteValue(1, 3) = 1) -> None:
        self.ngrams = ngrams

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        return [[0.0] for _ in X]


class ProbeClassifier(AlgorithmBase):
    def __init__(
        self,
        estimators: DiscreteValue(25, 100) = 50,
        rate: ContinuousValue(0.1, 10.0) = 1.0,
        loss: CategoricalValue("log", "hinge", "huber") = "log",
        shuffle: BooleanValue() = True,
    ) -> None:
        self.estimators = estimators
        self.rate = rate
        self.loss = loss
        self.shuffle = shuffle

    def run(
        self, X: MatrixContinuousDense, y: Target[VectorCategorical]
    ) -> VectorCategorical:
        _ = X
        return y


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    with isolated_registry(ProbeVectorizer, ProbeClassifier):
        yield


@pytest.fixture()
def graph() -> PrefixGraph:
    return build_prefix_graph(
        algorithms=[ProbeVectorizer, ProbeClassifier],
        input_types=(Seq[Document],),
        output_type=VectorCategorical,
        include_target=True,
    )


@pytest.fixture()
def surface(graph: PrefixGraph) -> ActionSurfaceIndex:
    return build_parameter_refinement_surface(
        full_surface=build_full_hierarchical_surface(
            graph=graph, run_id="run-1", generation=5
        ),
        eligible_algorithm_ids=(_VECTORIZER, _CLASSIFIER),
    )


def _evidence(
    *,
    evaluation_id: str,
    generation: int,
    trace_events: list[TraceEvent],
    pipeline_repr: str = f"{_VECTORIZER}(ngrams=1) -> {_CLASSIFIER}(rate=1.0)",
    status: ExecutionStatusStr = "SUCCESS",
    fitness: tuple[float, ...] | None = (0.8,),
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr=pipeline_repr,
        pipeline_json={},
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace=encode_trace_events(trace_events),
        status=status,
        fitness=fitness,
    )


def _render(
    *,
    surface: ActionSurfaceIndex,
    graph: PrefixGraph,
    evidence_window: tuple[PipelineEvidence, ...] = (),
    evidence_window_span: tuple[int, int] | None = None,
    base_model: ProbabilityModel | None = None,
    numeric_value_types: dict[str, NumericValueType] | None = None,
    all_evidence: tuple[PipelineEvidence, ...] | None = None,
) -> str:
    return render_parameter_cards_text(
        surface=surface,
        base_model=ProbabilityModel() if base_model is None else base_model,
        parameter_evidence=build_parameter_evidence_projection(
            evidence_window=evidence_window,
            surface=surface,
            eligible_algorithm_ids=(_VECTORIZER, _CLASSIFIER),
            exclude_inactive_nested=True,
            attribute_failures=True,
            all_evidence=evidence_window if all_evidence is None else all_evidence,
        ),
        prior_parameter_effects_by_algorithm={
            _VECTORIZER: _NO_PRIOR_EFFECTS,
            _CLASSIFIER: _NO_PRIOR_EFFECTS,
        },
        verdict_by_algorithm={_VECTORIZER: "explore", _CLASSIFIER: "rescue"},
        max_rendered_parameters=8,
        max_rendered_traces=3,
        numeric_value_types=(
            build_numeric_value_types(graph=graph)
            if numeric_value_types is None
            else numeric_value_types
        ),
        evidence_window_span=evidence_window_span,
    )


def _algorithm_block(rendered: str, algorithm_id: str) -> str:
    header = f"=== Eligible algorithm: {algorithm_id} ==="
    start = rendered.index(header)
    end = rendered.find("\n\n=== Eligible algorithm:", start)
    return rendered[start:] if end < 0 else rendered[start:end]


def _numeric_entry(rendered: str, target: str) -> list[str]:
    lines = rendered.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"- {target} ("))
    entry = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith("  ") or line.startswith("  - "):
            break
        entry.append(line)
    return entry


# --- Value types and the initial sampling distribution ---------------------------


def test_numeric_value_types_follow_the_declared_distributions(
    graph: PrefixGraph,
) -> None:
    value_types = build_numeric_value_types(graph=graph)

    assert value_types == {
        f"{_VECTORIZER}_ngrams": "int",
        f"{_CLASSIFIER}_estimators": "int",
        f"{_CLASSIFIER}_rate": "float",
    }
    full_surface = build_full_hierarchical_surface(
        graph=graph, run_id="run-1", generation=0
    )
    assert set(value_types) == {
        target.target
        for target in full_surface.targets
        if isinstance(target, NumericTarget)
    }


@pytest.mark.parametrize(
    ("target", "mean", "dev"),
    (
        (f"{_CLASSIFIER}_estimators", "62.5", "12.5"),
        (f"{_CLASSIFIER}_rate", "5.05", "1.65"),
        (f"{_VECTORIZER}_ngrams", "2", "0.5"),
    ),
)
def test_initial_sampling_distribution_matches_the_sampler(
    surface: ActionSurfaceIndex,
    graph: PrefixGraph,
    target: str,
    mean: str,
    dev: str,
) -> None:
    numeric_target = next(
        candidate
        for candidate in surface.targets
        if isinstance(candidate, NumericTarget) and candidate.target == target
    )
    sampler_model = ProbabilityModel()
    sampler = ModelSampler(sampler_model, random_state=0)
    low, high = numeric_target.bounds.mean_min, numeric_target.bounds.mean_max
    if build_numeric_value_types(graph=graph)[target] == "int":
        sampler.discrete(int(low), int(high), handle=target)
    else:
        sampler.continuous(low, high, handle=target)
    initialized = sampler_model.get_numeric(target)
    assert initialized is not None
    assert (
        fmt_trace_number(initialized.mean),
        fmt_trace_number(initialized.dev),
    ) == (
        mean,
        dev,
    )

    rendered = _render(surface=surface, graph=graph)

    assert (
        f"  sampling distribution: Gaussian mean={mean}, dev={dev} "
        "(initial, not yet updated)" in _numeric_entry(rendered, target)
    )


def test_learned_distribution_renders_without_initial_marker_or_warning(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    base_model = ProbabilityModel()
    base_model.set_numeric(f"{_CLASSIFIER}_rate", mean=0.71, dev=0.0)

    rendered = _render(surface=surface, graph=graph, base_model=base_model)

    entry = _numeric_entry(rendered, f"{_CLASSIFIER}_rate")
    assert "  sampling distribution: Gaussian mean=0.71, dev=0" in entry
    assert "Decision warning" not in rendered
    assert "Current state" not in rendered
    assert "point mass" not in rendered


def test_numeric_entry_names_value_type_and_one_declared_range(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    rendered = _render(surface=surface, graph=graph)

    estimators = _numeric_entry(rendered, f"{_CLASSIFIER}_estimators")
    rate = _numeric_entry(rendered, f"{_CLASSIFIER}_rate")
    ngrams = _numeric_entry(rendered, f"{_VECTORIZER}_ngrams")
    assert estimators[0] == f"- {_CLASSIFIER}_estimators (int)"
    assert rate[0] == f"- {_CLASSIFIER}_rate (float)"
    assert "  declared range: [25, 100]" in estimators
    assert "  declared range: [0.1, 10]" in rate
    assert "  declared range: [1, 3]" in ngrams
    assert "  legal dev range: [0, 75]" in estimators
    assert "legal mean range" not in rendered
    assert "legal clamp range" not in rendered


def test_numeric_target_without_value_type_is_rejected(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    value_types = build_numeric_value_types(graph=graph)
    del value_types[f"{_CLASSIFIER}_rate"]

    with pytest.raises(HierarchicalStageValidationError) as excinfo:
        _render(surface=surface, graph=graph, numeric_value_types=value_types)

    assert excinfo.value.details == {"target": f"{_CLASSIFIER}_rate"}


# --- Generation scopes ------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "header"),
    (
        ((3, 4), "Algorithm trajectory (gens 3–4):"),
        ((2, 2), "Algorithm trajectory (gen 2):"),
        (None, "Algorithm trajectory (no completed gens):"),
    ),
)
def test_trajectory_header_names_the_evidence_window(
    surface: ActionSurfaceIndex,
    graph: PrefixGraph,
    span: tuple[int, int] | None,
    header: str,
) -> None:
    rendered = _render(surface=surface, graph=graph, evidence_window_span=span)

    assert rendered.count(header) == 2
    assert "last H gens" not in rendered


def test_algorithm_without_window_evaluations_says_so_on_every_target(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    evidence_window = tuple(
        _evidence(
            evaluation_id=f"e{generation}",
            generation=generation,
            pipeline_repr=f"{_VECTORIZER}(ngrams={ngrams}) -> OtherClassifier()",
            trace_events=[
                TraceEvent(
                    method="discrete", handle=f"{_VECTORIZER}_ngrams", value=ngrams
                )
            ],
        )
        for generation, ngrams in ((3, 2), (4, 1))
    )

    rendered = _render(
        surface=surface,
        graph=graph,
        evidence_window=evidence_window,
        evidence_window_span=generation_span(evidence_window),
    )

    classifier = _algorithm_block(rendered, _CLASSIFIER)
    assert "Algorithm trajectory (gens 3–4):\n  - no evaluations\n" in classifier
    assert "  observed: no evaluations in gens 3–4" in _numeric_entry(
        classifier, f"{_CLASSIFIER}_rate"
    )
    assert "  observed labels: no evaluations in gens 3–4" in classifier
    assert (
        f"- {_CLASSIFIER}_shuffle\n  observed: no evaluations in gens 3–4" in classifier
    )

    vectorizer = _algorithm_block(rendered, _VECTORIZER)
    assert "Algorithm trajectory (gens 3–4):\n  - gen 3: evals=1" in vectorizer
    ngrams = _numeric_entry(vectorizer, f"{_VECTORIZER}_ngrams")
    assert "  observed: count=2, mean=1.5, range=[1, 2]" in ngrams
    assert (
        "  successful draws: n=2, range [1, 2], best fitness 0.800 at 2 | failed draws: none"
        in ngrams
    )


def test_algorithm_without_window_evaluations_shows_traces_from_all_gens(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    old_failure = _evidence(
        evaluation_id="old",
        generation=1,
        trace_events=[],
        status="ERROR",
        fitness=None,
    )
    evidence_window = (
        _evidence(
            evaluation_id="e4",
            generation=4,
            pipeline_repr=f"{_VECTORIZER}(ngrams=1) -> OtherClassifier()",
            trace_events=[],
        ),
    )

    rendered = _render(
        surface=surface,
        graph=graph,
        evidence_window=evidence_window,
        evidence_window_span=generation_span(evidence_window),
        all_evidence=(old_failure, *evidence_window),
    )

    classifier = _algorithm_block(rendered, _CLASSIFIER)
    assert (
        "Representative outcomes (examples from all gens; none in gen 4):\n"
        "  - gen 1: failure (ERROR, raising step not recorded), pipeline="
    ) in classifier
    vectorizer = _algorithm_block(rendered, _VECTORIZER)
    assert "Representative outcomes (examples):\n  - gen 4: success" in vectorizer


def test_categorical_option_without_success_shows_its_draws(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    handle = f"{_CLASSIFIER}_loss"
    evidence_window = (
        _evidence(
            evaluation_id="failed",
            generation=4,
            trace_events=[
                TraceEvent(method="categorical", handle=handle, value=1, label="hinge")
            ],
            status="ERROR",
            fitness=None,
        ),
        _evidence(evaluation_id="no-draw", generation=4, trace_events=[]),
    )

    rendered = _render(
        surface=surface,
        graph=graph,
        evidence_window=evidence_window,
        evidence_window_span=generation_span(evidence_window),
    )

    classifier = _algorithm_block(rendered, _CLASSIFIER)
    assert "  - hinge: 0 successes (1 draw) | p=0.33" in classifier
    assert "  recent values: hinge\n" in classifier


def test_unsampled_target_of_an_evaluated_algorithm_keeps_none(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    evidence_window = (
        _evidence(
            evaluation_id="e4",
            generation=4,
            trace_events=[
                TraceEvent(method="continuous", handle=f"{_CLASSIFIER}_rate", value=1.0)
            ],
        ),
    )

    rendered = _render(
        surface=surface,
        graph=graph,
        evidence_window=evidence_window,
        evidence_window_span=generation_span(evidence_window),
    )

    classifier = _algorithm_block(rendered, _CLASSIFIER)
    assert "  observed: none" in _numeric_entry(classifier, f"{_CLASSIFIER}_estimators")
    assert "  observed labels: none" in classifier
    # No categorical draws render as a dash, never as a label that could read "None".
    assert "  recent values: —\n" in classifier
    assert "no evaluations" not in classifier


def test_no_window_evaluations_before_the_first_generation(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    rendered = _render(surface=surface, graph=graph, evidence_window_span=None)

    assert "  observed: no evaluations yet" in _numeric_entry(
        rendered, f"{_CLASSIFIER}_rate"
    )
    assert "  observed labels: no evaluations yet" in rendered
    assert "no evaluations in" not in rendered


def test_observed_change_names_the_compared_generations(
    surface: ActionSurfaceIndex, graph: PrefixGraph
) -> None:
    window = (
        _evidence(evaluation_id="g1", generation=1, trace_events=[], fitness=(0.7,)),
        _evidence(evaluation_id="g2", generation=2, trace_events=[], fitness=(0.75,)),
    )

    classifier = _algorithm_block(
        _render(
            surface=surface,
            graph=graph,
            evidence_window=window,
            evidence_window_span=(1, 2),
        ),
        _CLASSIFIER,
    )

    assert (
        "Observed change:\n"
        "  - change in mean fitness (gen 1 → gen 2): +0.050\n"
        "  - change in best fitness (gen 1 → gen 2): +0.050\n"
        "  - change in success rate (gen 1 → gen 2): +0.00\n"
    ) in classifier
    assert "over window" not in classifier


# --- K1: categorical labels through the catalog -----------------------------------


def test_trace_value_outside_the_catalog_falls_back_to_trace_label(
    surface: ActionSurfaceIndex, caplog: pytest.LogCaptureFixture
) -> None:
    handle = f"{_CLASSIFIER}_loss"
    evidence_window = (
        _evidence(
            evaluation_id="mapped",
            generation=4,
            trace_events=[
                TraceEvent(
                    method="categorical", handle=handle, value=1, label="'hinge'"
                )
            ],
        ),
        _evidence(
            evaluation_id="stale",
            generation=4,
            trace_events=[
                TraceEvent(method="categorical", handle=handle, value=7, label="'gone'")
            ],
        ),
    )

    with caplog.at_level(logging.WARNING, logger=_PROJECTION_LOGGER):
        projection = build_parameter_evidence_projection(
            evidence_window=evidence_window,
            surface=surface,
            eligible_algorithm_ids=(_CLASSIFIER,),
        )

    categorical = projection["categorical"]
    assert isinstance(categorical, dict)
    assert categorical[handle] == {"observed_labels": {"hinge": 1, "'gone'": 1}}
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert handle in warnings[0].getMessage()
    assert "7" in warnings[0].getMessage()


def test_catalog_mapped_labels_log_nothing(
    surface: ActionSurfaceIndex, caplog: pytest.LogCaptureFixture
) -> None:
    handle = f"{_CLASSIFIER}_loss"
    evidence_window = (
        _evidence(
            evaluation_id="mapped",
            generation=4,
            trace_events=[
                TraceEvent(
                    method="categorical", handle=handle, value=2, label="'huber'"
                )
            ],
        ),
    )

    with caplog.at_level(logging.WARNING, logger=_PROJECTION_LOGGER):
        projection = build_parameter_evidence_projection(
            evidence_window=evidence_window,
            surface=surface,
            eligible_algorithm_ids=(_CLASSIFIER,),
        )

    categorical = projection["categorical"]
    assert isinstance(categorical, dict)
    assert categorical[handle] == {"observed_labels": {"huber": 1}}
    assert not caplog.records


# --- Stage-3 response example ------------------------------------------------------


def _fill_placeholders(value: object) -> object:
    """Replace the manifest's typed placeholders with values of the right shape."""

    if isinstance(value, dict):
        return {key: _fill_placeholders(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill_placeholders(item) for item in value]
    if isinstance(value, str) and value.startswith(("<number", "<positive number")):
        return 0.5
    if value == "<weak | moderate | strong>":
        return "moderate"
    if value == "<prefer | avoid>":
        return "prefer"
    return value


def test_stage3_prompt_renders_the_manifest_example() -> None:
    bundle = load_prompt_bundle(strategy="hierarchical", version="parameter_refinement")

    assert "response_contract_expected_json" in bundle.manifest.required_vars
    assert "parameter_refinement_expected_json" not in bundle.manifest.required_vars
    assert "{{response_contract_expected_json}}" in bundle.system_template
    assert "Decision warning" not in bundle.system_template


def test_stage3_example_uses_one_placeholder_target_per_family(
    surface: ActionSurfaceIndex,
) -> None:
    bundle = load_prompt_bundle(strategy="hierarchical", version="parameter_refinement")
    example = bundle.manifest.response_contract.expected_json_output
    families = (
        "categorical_actions",
        "numeric_prior_actions",
        "numeric_diversify_actions",
        "numeric_clamps",
        "boolean_prior_actions",
    )
    targets = [action["target"] for family in families for action in example[family]]

    assert all(target.startswith("ExampleAlgorithm_") for target in targets)
    assert len(set(targets)) == len(targets) == len(families)

    filled = _fill_placeholders(example)
    assert isinstance(filled, dict)
    decision = parse_parameter_refinement_payload(
        payload=filled, cluster_id="cluster", surface=surface
    )

    assert decision.actions == ()
    assert len(decision.rejected_actions) == len(families)
    assert {rejected.reason for rejected in decision.rejected_actions} == {
        "unknown_target"
    }


def test_numeric_outcome_line_splits_successful_and_failed_draws() -> None:
    from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.parameter_text import (
        _render_numeric_outcome_line,
    )

    payload = {
        "success_count": 3,
        "success_min": 0.0142,
        "success_max": 0.0384,
        "best_fitness": 0.7231,
        "best_value": 0.0292,
        "failure_count": 2,
        "failure_min": 0.0185,
        "failure_max": 0.0336,
    }

    assert _render_numeric_outcome_line(payload) == (
        "successful draws: n=3, range [0.0142, 0.0384], best fitness 0.723 at 0.0292"
        " | failed draws: n=2, range [0.0185, 0.0336]"
    )
    assert _render_numeric_outcome_line({}) is None
    assert (
        _render_numeric_outcome_line(
            {**payload, "success_count": 0, "failure_count": 0}
        )
        is None
    )
    assert _render_numeric_outcome_line({**payload, "success_count": 0}) == (
        "successful draws: none | failed draws: n=2, range [0.0185, 0.0336]"
    )
    with pytest.raises(HierarchicalStageValidationError):
        _render_numeric_outcome_line({"success_count": 1})
