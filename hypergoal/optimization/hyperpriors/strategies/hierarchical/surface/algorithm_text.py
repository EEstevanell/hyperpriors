"""Algorithm-facing prompt text for hierarchical Stage 2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.context.algorithm_prompt_metadata import (
    render_algorithm_prompt_metadata_lines,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    GenerationEvaluationCounts,
    format_generation_range,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    AlgorithmOddsRequest,
    render_generation_request_fragment,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.glossary import (
    render_nested_position_line,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    fmt_probability,
    render_failure_attribution_text,
    render_hierarchical_trace_line,
    render_optional_metric,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.common import (
    _target_owner_algorithm,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
)

_ALGORITHM_TRACE_EXAMPLE_BUDGET = 5
_ALL_ZERO_EVIDENCE_INTRO = (
    "All algorithms in this cluster have 0 evaluations in all gens; there is no "
    "empirical differentiation yet."
)
_ZERO_EVIDENCE_GROUP_HEADER = "Algorithms with 0 evaluations in all gens:"


@dataclass(frozen=True, slots=True)
class _CardInputs:
    """What one Stage-2 card renders from."""

    algorithm_id: str
    summary: Mapping[str, object]
    requests: tuple[AlgorithmOddsRequest, ...]
    evaluation_counts: Mapping[int, GenerationEvaluationCounts]
    nested: bool


def render_algorithm_cards_text(
    *,
    surface: Mapping[str, object],
    parameter_surface: ActionSurfaceIndex,
    algorithm_evidence: tuple[dict[str, object], ...],
    evaluation_counts: Mapping[int, GenerationEvaluationCounts],
    algorithm_odds_requests: Mapping[str, Sequence[AlgorithmOddsRequest]] | None = None,
    cluster: ClusterDescriptor | None = None,
) -> str:
    """Render Stage-2 algorithm cards for one focused cluster.

    ``evaluation_counts`` holds the evaluations of each generation of the recent
    evidence window (empty before any generation completed), and
    ``algorithm_odds_requests`` the algorithm-level odds requests applied to them.
    The cards of a nested ``cluster`` begin with its position line, and its odds
    requests are marked as having no effect on selection.

    Raises:
        HierarchicalStageValidationError: If a cluster algorithm has no evidence
            summary, or the window counts, trajectory bins and requests disagree.
    """

    entries = surface.get("algorithms")
    algorithm_entries = entries if isinstance(entries, list) else []
    parameter_preview_by_algorithm = _build_stage2_parameter_preview_map(
        surface=parameter_surface
    )
    evidence_by_algorithm = {
        str(item.get("algorithm_id")): item
        for item in algorithm_evidence
        if isinstance(item, dict) and isinstance(item.get("algorithm_id"), str)
    }
    requests_by_algorithm = algorithm_odds_requests or {}
    position_line = (
        render_nested_position_line(cluster)
        if cluster is not None and cluster.nested_selectors
        else None
    )

    cards: list[str] = []
    zero_evidence_cards: list[str] = []
    for entry in algorithm_entries:
        if not isinstance(entry, dict):
            continue
        algorithm_id = str(entry.get("algorithm_id"))
        summary = evidence_by_algorithm.get(algorithm_id)
        if summary is None:
            raise HierarchicalStageValidationError(
                "Stage-2 cluster algorithm has no evidence summary.",
                details={"algorithm_id": algorithm_id},
            )
        card_inputs = _CardInputs(
            algorithm_id=algorithm_id,
            summary=summary,
            requests=tuple(requests_by_algorithm.get(algorithm_id, ())),
            evaluation_counts=evaluation_counts,
            nested=position_line is not None,
        )
        preview = parameter_preview_by_algorithm.get(algorithm_id)
        if int(summary.get("evaluations", 0)) == 0:
            zero_evidence_cards.append(
                _render_zero_evidence_algorithm_card(card_inputs, preview=preview)
            )
        else:
            cards.append(_render_algorithm_card(card_inputs, preview=preview))

    if not cards and not zero_evidence_cards:
        return "No algorithms available."
    if not cards:
        blocks = [_ALL_ZERO_EVIDENCE_INTRO, *zero_evidence_cards]
    elif zero_evidence_cards:
        blocks = [
            _ZERO_EVIDENCE_GROUP_HEADER + "\n\n" + "\n\n".join(zero_evidence_cards),
            *cards,
        ]
    else:
        blocks = cards
    if position_line is not None:
        blocks.insert(0, position_line)
    return "\n\n".join(blocks)


def _render_algorithm_card(
    inputs: _CardInputs, *, preview: dict[str, list[str]] | None
) -> str:
    algorithm_id = inputs.algorithm_id
    summary = inputs.summary
    lines = [
        f"=== Algorithm: {algorithm_id} ===",
        "",
        _render_sampling_now_line(inputs),
    ]
    metadata_lines = render_algorithm_prompt_metadata_lines(algorithm_id)
    if metadata_lines:
        lines.extend(("", "Model profile:", *metadata_lines))
    lines.append("")
    lines.extend(_render_search_history_lines(inputs))

    failure_count = summary.get("failures")
    failure_text = (
        render_failure_attribution_text(
            summary.get("failure_attribution"),
            own_label="this algorithm's step",
            self_algorithm=algorithm_id,
        )
        if isinstance(failure_count, int) and failure_count > 0
        else None
    )
    lines.extend(
        ("", "Failure pattern (all gens):", f"- {failure_text or 'none observed'}")
    )

    lines.extend(("", "Visible Stage-3 parameters:"))
    lines.extend(_render_stage2_parameter_preview_lines(preview=preview))

    lines.extend(
        (
            "",
            "Representative traces (examples from all gens, up to "
            f"{_ALGORITHM_TRACE_EXAMPLE_BUDGET}):",
        )
    )
    outcome_traces = summary.get("outcome_traces")
    traces = [
        trace
        for trace in (
            outcome_traces if isinstance(outcome_traces, tuple | list) else ()
        )
        if isinstance(trace, dict)
    ]
    lines.extend(
        "- "
        + render_hierarchical_trace_line(trace, owner=algorithm_id, local_view="stage2")
        for trace in traces
    )
    if not traces:
        lines.append("- none")
    return "\n".join(lines)


def _render_zero_evidence_algorithm_card(
    inputs: _CardInputs, *, preview: dict[str, list[str]] | None
) -> str:
    lines = [f"=== Algorithm: {inputs.algorithm_id} ==="]
    metadata_lines = render_algorithm_prompt_metadata_lines(inputs.algorithm_id)
    if metadata_lines:
        lines.extend(("Model profile:", *metadata_lines))
    if inputs.requests:
        lines.extend(_render_search_history_lines(inputs))
    lines.append("Visible Stage-3 parameters:")
    lines.extend(_render_stage2_parameter_preview_lines(preview=preview))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sampling and search history
# ---------------------------------------------------------------------------


def _render_sampling_now_line(inputs: _CardInputs) -> str:
    """Render the algorithm's observed share of the recent window's evaluations."""

    span = _window_span(inputs)
    received = sum(
        counts.received(inputs.algorithm_id)
        for counts in inputs.evaluation_counts.values()
    )
    total = sum(counts.total for counts in inputs.evaluation_counts.values())
    return (
        f"Sampling now: in {received} of {total} evaluations in "
        f"{format_generation_range(span)} (share {fmt_probability(received / total)})"
    )


def _render_search_history_lines(inputs: _CardInputs) -> list[str]:
    """Render one line per window generation, or where the algorithm was last seen.

    A generation line names how many of the generation's evaluations ran the
    algorithm, the odds request applied to it, and the fitness of those evaluations.
    Generation lines are left out when the algorithm received no window evaluation
    and no request.
    """

    span_text = format_generation_range(_window_span(inputs))
    bins_by_generation = _trajectory_bins_by_generation(inputs)
    request_by_generation = _requests_by_generation(inputs)
    received = sum(
        counts.received(inputs.algorithm_id)
        for counts in inputs.evaluation_counts.values()
    )
    lines = [f"Search history ({span_text}):"]
    if received > 0 or request_by_generation:
        for generation, counts in sorted(inputs.evaluation_counts.items()):
            fragments = [
                render_generation_request_fragment(
                    generation=generation,
                    counts=counts,
                    algorithm_id=inputs.algorithm_id,
                    request=request_by_generation.get(generation),
                    nested=inputs.nested,
                )
            ]
            bin_item = bins_by_generation.get(generation)
            if bin_item is not None:
                fragments.append(
                    f"best={render_optional_metric(bin_item.get('best_fitness'))}, "
                    f"mean={render_optional_metric(bin_item.get('mean_fitness'))}"
                )
            lines.append("- " + " | ".join(fragments))
    if received == 0:
        lines.append(_render_window_absence_line(inputs, span_text=span_text))
    return lines


def _render_window_absence_line(inputs: _CardInputs, *, span_text: str) -> str:
    summary = inputs.summary
    evaluations = int(summary.get("evaluations", 0))
    if evaluations == 0:
        return f"- no evaluations in {span_text}; never evaluated"
    last_generation = summary.get("last_evaluated_generation")
    if not isinstance(last_generation, int):
        raise HierarchicalStageValidationError(
            "An evaluated algorithm's summary must record its last evaluated "
            "generation.",
            details={
                "algorithm_id": inputs.algorithm_id,
                "last_evaluated_generation": last_generation,
            },
        )
    return (
        f"- no evaluations in {span_text}; last evaluated in gen {last_generation} "
        f"(all gens: {evaluations} evals, {summary.get('successes', 0)} ok, "
        f"best={render_optional_metric(summary.get('best_fitness'))})"
    )


def _window_span(inputs: _CardInputs) -> tuple[int, int]:
    if not inputs.evaluation_counts:
        raise HierarchicalStageValidationError(
            "Stage-2 window evidence is required to render an algorithm's sampling "
            "and search history.",
            details={"algorithm_id": inputs.algorithm_id},
        )
    return min(inputs.evaluation_counts), max(inputs.evaluation_counts)


def _trajectory_bins_by_generation(
    inputs: _CardInputs,
) -> dict[int, Mapping[str, object]]:
    """Index the window trajectory bins, checking them against the window counts."""

    trajectory = inputs.summary.get("trajectory", ())
    bins: dict[int, Mapping[str, object]] = {}
    for bin_item in trajectory if isinstance(trajectory, tuple | list) else ():
        if not isinstance(bin_item, Mapping):
            continue
        generation = bin_item.get("generation")
        counts = (
            inputs.evaluation_counts.get(generation)
            if isinstance(generation, int)
            else None
        )
        if counts is None or bin_item.get("evaluations") != counts.received(
            inputs.algorithm_id
        ):
            raise HierarchicalStageValidationError(
                "Stage-2 trajectory bin disagrees with the window evaluation counts.",
                details={
                    "algorithm_id": inputs.algorithm_id,
                    "generation": generation,
                    "bin_evaluations": bin_item.get("evaluations"),
                    "window_generations": sorted(inputs.evaluation_counts),
                },
            )
        bins[generation] = bin_item
    return bins


def _requests_by_generation(inputs: _CardInputs) -> dict[int, AlgorithmOddsRequest]:
    by_generation: dict[int, AlgorithmOddsRequest] = {}
    for request in inputs.requests:
        if (
            request.generation not in inputs.evaluation_counts
            or request.generation in by_generation
        ):
            raise HierarchicalStageValidationError(
                "Stage-2 odds requests must be unique per window generation.",
                details={
                    "algorithm_id": inputs.algorithm_id,
                    "generation": request.generation,
                    "window_generations": sorted(inputs.evaluation_counts),
                },
            )
        by_generation[request.generation] = request
    return by_generation


# ---------------------------------------------------------------------------
# Parameter preview helpers
# ---------------------------------------------------------------------------


def _build_stage2_parameter_preview_map(
    *, surface: ActionSurfaceIndex
) -> dict[str, dict[str, list[str]]]:
    preview_by_algorithm: dict[str, dict[str, list[str]]] = {}
    for target in surface.targets:
        owner = _target_owner_algorithm(target)
        if owner is None:
            continue
        preview = preview_by_algorithm.setdefault(
            owner,
            {"categorical": [], "numeric": [], "boolean": []},
        )
        local_name = _render_local_parameter_name(owner=owner, target=target.target)
        if isinstance(target, CategoricalTarget):
            preview["categorical"].append(
                _render_stage2_categorical_preview_item(
                    local_name=local_name,
                    target=target,
                )
            )
        elif isinstance(target, NumericTarget):
            preview["numeric"].append(local_name)
        elif isinstance(target, BooleanTarget):
            preview["boolean"].append(local_name)
    for preview in preview_by_algorithm.values():
        for key in ("categorical", "numeric", "boolean"):
            preview[key] = sorted(set(preview[key]))
    return preview_by_algorithm


def _render_local_parameter_name(*, owner: str, target: str) -> str:
    prefix = f"{owner}_"
    if target.startswith(prefix):
        return target[len(prefix) :]
    return target


def _render_stage2_parameter_preview_lines(
    *, preview: dict[str, list[str]] | None
) -> list[str]:
    if preview is None:
        return ["- none visible"]
    lines: list[str] = []
    for label in ("categorical", "numeric", "boolean"):
        names = preview.get(label, [])
        if names:
            lines.append(f"- {label}: {', '.join(names)}")
    return lines or ["- none visible"]


def _render_stage2_categorical_preview_item(
    *,
    local_name: str,
    target: CategoricalTarget,
) -> str:
    labels = [
        option.label for option in target.option_catalog if option.label is not None
    ]
    if not labels:
        return local_name
    return f"{local_name} [{', '.join(labels)}]"
