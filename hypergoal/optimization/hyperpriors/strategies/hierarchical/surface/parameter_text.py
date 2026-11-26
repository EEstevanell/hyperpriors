"""Parameter-facing prompt text for hierarchical Stage 3."""

from __future__ import annotations

from collections.abc import Mapping

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    ActionTarget,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    format_generation_range,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.builders import (
    NumericValueType,
    _rank_parameter_targets,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.common import (
    _normalize,
    _target_owner_algorithm,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    fmt_fitness,
    fmt_probability,
    fmt_trace_number,
    render_change_lines,
    render_hierarchical_trace_line,
    render_recent_fragment,
    render_recent_label_fragment,
    render_trajectory_lines,
    should_render_delta_block,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    AlgorithmAssessmentDecision,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.params import NumericParam, default_numeric_dev


def render_parameter_cards_text(
    *,
    surface: ActionSurfaceIndex,
    base_model: ProbabilityModel,
    parameter_evidence: dict[str, object],
    prior_parameter_effects_by_algorithm: Mapping[str, str],
    verdict_by_algorithm: Mapping[str, str],
    max_rendered_parameters: int,
    max_rendered_traces: int,
    numeric_value_types: Mapping[str, NumericValueType],
    evidence_window_span: tuple[int, int] | None,
) -> str:
    """Render Stage-3 parameter cards grouped by eligible algorithm.

    ``evidence_window_span`` is the generation span of the evidence window (``None``
    before any generation completed); it labels the trajectory and the "observed" lines
    of algorithms with no evaluations in the window. ``numeric_value_types`` gives the
    value type the sampler draws for each numeric target, and
    ``prior_parameter_effects_by_algorithm`` each eligible algorithm's prior-generation
    parameter-level effects.

    Raises:
        HierarchicalStageValidationError: If a numeric target has no value type or
            inconsistent bounds, or an algorithm has no prior-effects text.
    """

    ranked_targets = _rank_parameter_targets(
        surface=surface,
        base_model=base_model,
        parameter_evidence=parameter_evidence,
    )
    evidence_by_algorithm = parameter_evidence.get("by_algorithm")
    local_projection_by_algorithm = (
        evidence_by_algorithm if isinstance(evidence_by_algorithm, dict) else {}
    )

    window_text = format_generation_range(evidence_window_span)
    no_window_evaluations_text = (
        "no evaluations yet"
        if evidence_window_span is None
        else f"no evaluations in {window_text}"
    )

    grouped_targets: dict[str, list[ActionTarget]] = {}
    owner_order: list[str] = []
    for target in ranked_targets:
        owner = _target_owner_algorithm(target) or "unknown"
        if owner not in grouped_targets:
            grouped_targets[owner] = []
            owner_order.append(owner)
        grouped_targets[owner].append(target)

    algorithm_blocks: list[str] = []
    for owner in owner_order:
        verdict = verdict_by_algorithm.get(owner, "unknown")
        local_projection = local_projection_by_algorithm.get(owner)
        local_payload = local_projection if isinstance(local_projection, dict) else {}
        local_items = local_payload.get("items")
        recent_items = local_items if isinstance(local_items, tuple | list) else ()
        trajectory = local_payload.get("trajectory", ())
        # An empty trajectory means the algorithm ran in no evaluation of the window;
        # otherwise "none" means it ran but this target was never drawn.
        no_observation_text = "none" if trajectory else no_window_evaluations_text
        lines = [
            f"=== Eligible algorithm: {owner} ===",
            f"Stage-2 verdict: {verdict}",
            f"Algorithm trajectory ({window_text}):",
            *(
                render_trajectory_lines(
                    trajectory=trajectory, max_bins=None, indent="  "
                )
                if trajectory
                else ["  - no evaluations"]
            ),
        ]
        if should_render_delta_block(trajectory):
            lines.extend(
                (
                    "Observed change:",
                    *render_change_lines(
                        trajectory=trajectory,
                        delta_mean_fitness=local_payload.get("delta_mean_fitness"),
                        delta_best_fitness=local_payload.get("delta_best_fitness"),
                        delta_success_rate=local_payload.get("delta_success_rate"),
                        indent="  ",
                    ),
                )
            )
        lines.append("Observed parameter patterns:")

        categorical_targets = [
            target
            for target in grouped_targets[owner]
            if isinstance(target, CategoricalTarget)
        ]
        if categorical_targets:
            lines.append("Categorical targets:")
            for target in categorical_targets:
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, dict) and item.get("target") == target.target
                ][-3:]
                categorical_payload = _summary_payload(
                    local_payload.get("categorical"),
                    target.target,
                )
                categorical_fitness_map = local_payload.get("categorical_fitness")
                fitness_by_label = (
                    categorical_fitness_map.get(target.target)
                    if isinstance(categorical_fitness_map, dict)
                    else None
                )
                categorical_fitness_counts_map = local_payload.get(
                    "categorical_fitness_counts"
                )
                success_count_by_label = (
                    categorical_fitness_counts_map.get(target.target)
                    if isinstance(categorical_fitness_counts_map, dict)
                    else None
                )
                weights = base_model.get_categorical(
                    target.target, n_options=target.n_options
                )
                probabilities = _normalize(
                    weights or tuple(1.0 for _ in target.option_catalog)
                )
                prob_by_label = {
                    option.label: float(prob)
                    for option, prob in zip(
                        target.option_catalog, probabilities, strict=False
                    )
                    if option.label is not None
                }
                lines.append(f"- {target.target}")
                lines.extend(
                    _render_categorical_observed_lines(
                        categorical_payload,
                        legal_labels=tuple(
                            option.label
                            for option in target.option_catalog
                            if option.label is not None
                        ),
                        fitness_by_label=fitness_by_label,
                        prob_by_label=prob_by_label,
                        success_count_by_label=success_count_by_label,
                        no_observation_text=no_observation_text,
                    )
                )
                lines.append(
                    f"  recent values: {render_recent_label_fragment(recent_values)}"
                )

        numeric_targets = [
            target
            for target in grouped_targets[owner]
            if isinstance(target, NumericTarget)
        ]
        if numeric_targets:
            lines.append("Numeric targets:")
            for target in numeric_targets:
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, dict) and item.get("target") == target.target
                ][-3:]
                numeric_payload = _summary_payload(
                    local_payload.get("numeric"),
                    target.target,
                )
                value_type = _numeric_value_type(target, numeric_value_types)
                sampling_distribution = _render_sampling_distribution(
                    base_model.get_numeric(target.target),
                    target=target,
                    value_type=value_type,
                )
                observed = _render_numeric_summary_line(
                    numeric_payload, no_observation_text=no_observation_text
                )
                lines.extend(
                    (
                        f"- {target.target} ({value_type})",
                        f"  sampling distribution: {sampling_distribution}",
                        f"  observed: {observed}",
                    )
                )
                outcome_line = _render_numeric_outcome_line(
                    _summary_payload(
                        local_payload.get("numeric_outcomes"), target.target
                    )
                )
                if outcome_line is not None:
                    lines.append(f"  {outcome_line}")
                lines.extend(
                    (
                        f"  recent values: {_render_recent_numeric_values(recent_values)}",
                        f"  declared range: {_render_declared_range(target, value_type=value_type)}",
                        "  legal dev range: "
                        f"[{fmt_trace_number(target.bounds.dev_min)}, {fmt_trace_number(target.bounds.dev_max)}]",
                    )
                )

        boolean_targets = [
            target
            for target in grouped_targets[owner]
            if isinstance(target, BooleanTarget)
        ]
        if boolean_targets:
            lines.append("Boolean targets:")
            for target in boolean_targets:
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, dict) and item.get("target") == target.target
                ][-3:]
                boolean_payload = _summary_payload(
                    local_payload.get("boolean"),
                    target.target,
                )
                prior = base_model.get_boolean(target.target)
                observed = _render_boolean_summary_line(
                    boolean_payload, no_observation_text=no_observation_text
                )
                lines.extend(
                    (
                        f"- {target.target}",
                        f"  observed: {observed}",
                        f"  current p_true: {fmt_probability(0.5 if prior is None else float(prior))}",
                        f"  recent values: {render_recent_fragment(recent_values)}",
                        "  legal p_true range: "
                        f"[{fmt_probability(target.bounds.p_true_min)}, {fmt_probability(target.bounds.p_true_max)}]",
                    )
                )

        lines.append(
            f"Representative outcomes (examples from all gens; none in {window_text}):"
            if local_payload.get("trace_scope") == "all_gens"
            else "Representative outcomes (examples):"
        )
        local_outcome_traces = local_payload.get("outcome_traces")
        traces = (
            local_outcome_traces
            if isinstance(local_outcome_traces, tuple | list)
            else ()
        )
        if traces:
            for trace in traces:
                if not isinstance(trace, dict):
                    continue
                lines.append(
                    "  - "
                    + render_hierarchical_trace_line(
                        trace, owner=owner, local_view="stage3"
                    )
                )
        else:
            lines.append("  - none")

        prior_effects_text = prior_parameter_effects_by_algorithm.get(owner)
        if prior_effects_text is None:
            raise HierarchicalStageValidationError(
                "Stage-3 eligible algorithm has no prior parameter-effects text.",
                details={"algorithm_id": owner},
            )
        lines.extend(prior_effects_text.splitlines())

        algorithm_blocks.append("\n".join(lines))

    return (
        "\n\n".join(algorithm_blocks)
        if algorithm_blocks
        else "No eligible parameter targets."
    )


def render_parameter_target_inventory_text(*, surface: ActionSurfaceIndex) -> str:
    """Render a Stage-2 legality inventory grouped by owner algorithm."""

    grouped_targets: dict[str, list[ActionTarget]] = {}
    owner_order: list[str] = []
    for target in surface.targets:
        owner = _target_owner_algorithm(target)
        if owner is None:
            continue
        if owner not in grouped_targets:
            grouped_targets[owner] = []
            owner_order.append(owner)
        grouped_targets[owner].append(target)

    if not owner_order:
        return "(none)"

    blocks: list[str] = []
    for owner in owner_order:
        categorical = sorted(
            _render_categorical_target_inventory_entry(target)
            for target in grouped_targets[owner]
            if isinstance(target, CategoricalTarget)
        )
        numeric = sorted(
            target.target
            for target in grouped_targets[owner]
            if isinstance(target, NumericTarget)
        )
        boolean = sorted(
            target.target
            for target in grouped_targets[owner]
            if isinstance(target, BooleanTarget)
        )
        lines = [f"=== Algorithm: {owner} ==="]
        if categorical:
            lines.extend(
                _render_target_inventory_group("Categorical targets", categorical)
            )
        if numeric:
            lines.extend(_render_target_inventory_group("Numeric targets", numeric))
        if boolean:
            lines.extend(_render_target_inventory_group("Boolean targets", boolean))
        if len(lines) == 1:
            lines.append("- (none)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_eligible_algorithms_text(
    decision: AlgorithmAssessmentDecision,
) -> str:
    """Render the Stage-3 eligible algorithm subset from Stage-2 verdicts."""

    eligible_lines: list[str] = []
    for assessment in decision.algorithm_assessments:
        if assessment.verdict not in {"exploit", "explore", "rescue"}:
            continue
        rationale = _compact_rationale_snippet(assessment.rationale)
        eligible_lines.append(
            f"- {assessment.algorithm_id} ({assessment.verdict}): {rationale}"
        )
    if not eligible_lines:
        return "No eligible algorithms from Stage 2. Emit no parameter actions."
    return "\n".join(eligible_lines)


def _render_option_probability_lines(
    *,
    target: CategoricalTarget,
    probabilities: tuple[float, ...],
) -> list[str]:
    return [
        f"  - {option.label}: {fmt_probability(probability)}"
        for option, probability in zip(
            target.option_catalog, probabilities, strict=False
        )
        if option.label is not None
    ]


def _numeric_value_type(
    target: NumericTarget, numeric_value_types: Mapping[str, NumericValueType]
) -> NumericValueType:
    value_type = numeric_value_types.get(target.target)
    if value_type is None:
        raise HierarchicalStageValidationError(
            "Stage-3 numeric target has no recorded value type.",
            details={"target": target.target},
        )
    return value_type


def _render_sampling_distribution(
    prior: NumericParam | None,
    *,
    target: NumericTarget,
    value_type: NumericValueType,
) -> str:
    """Render the Gaussian the sampler draws ``target`` from, before any overlay.

    Without a learned entry the sampler starts from the midpoint of the declared range
    with the default spread, exactly as ``ModelSampler`` initializes it.
    """

    if prior is not None:
        return (
            f"Gaussian mean={fmt_trace_number(prior.mean)}, "
            f"dev={fmt_trace_number(prior.dev)}"
        )
    low, high = target.bounds.mean_min, target.bounds.mean_max
    initial_dev = default_numeric_dev(low, high, discrete=value_type == "int")
    return (
        f"Gaussian mean={fmt_trace_number((low + high) / 2.0)}, "
        f"dev={fmt_trace_number(initial_dev)} (initial, not yet updated)"
    )


def _render_declared_range(
    target: NumericTarget, *, value_type: NumericValueType
) -> str:
    """Render the declared range, which bounds both the mean and the clamp."""

    bounds = target.bounds
    if (bounds.mean_min, bounds.mean_max) != (bounds.clamp_min, bounds.clamp_max):
        raise HierarchicalStageValidationError(
            "Stage-3 numeric target has different mean and clamp ranges.",
            details={
                "target": target.target,
                "mean_range": [bounds.mean_min, bounds.mean_max],
                "clamp_range": [bounds.clamp_min, bounds.clamp_max],
            },
        )
    if value_type == "int":
        if not all(float(v).is_integer() for v in (bounds.mean_min, bounds.mean_max)):
            raise HierarchicalStageValidationError(
                "Stage-3 integer target has a non-integer declared range.",
                details={
                    "target": target.target,
                    "declared_range": [bounds.mean_min, bounds.mean_max],
                },
            )
        return f"[{int(bounds.mean_min)}, {int(bounds.mean_max)}]"
    return f"[{fmt_trace_number(bounds.mean_min)}, {fmt_trace_number(bounds.mean_max)}]"


def _render_target_inventory_group(title: str, targets: list[str]) -> list[str]:
    lines = [f"{title}:"]
    if not targets:
        lines.append("- (none)")
        return lines
    lines.extend(f"- {target}" for target in targets)
    return lines


def _render_categorical_target_inventory_entry(target: CategoricalTarget) -> str:
    labels = [
        option.label for option in target.option_catalog if option.label is not None
    ]
    if not labels:
        return target.target
    return f"{target.target} options=[{', '.join(labels)}]"


def _compact_rationale_snippet(rationale: str | None, max_words: int = 14) -> str:
    if not isinstance(rationale, str) or not rationale.strip():
        return "No rationale provided."
    words = rationale.strip().split()
    if len(words) <= max_words:
        return rationale.strip()
    return " ".join(words[:max_words]) + " ..."


def _summary_payload(payload: object, target: str) -> dict[str, object]:
    if not isinstance(payload, dict):
        return {}
    item = payload.get(target)
    return item if isinstance(item, dict) else {}


def _render_categorical_observed_lines(
    payload: dict[str, object],
    *,
    legal_labels: tuple[str, ...],
    fitness_by_label: dict[str, float] | None = None,
    prob_by_label: dict[str, float] | None = None,
    success_count_by_label: dict[str, int] | None = None,
    no_observation_text: str,
) -> list[str]:
    observed = payload.get("observed_labels")
    observed_labels = observed if isinstance(observed, dict) else {}

    # Build per-option tuples: (label, total_count, mean_fitness_or_None, success_count_or_None, probability_or_None).
    options: list[tuple[str, int, float | None, int | None, float | None]] = []
    for label, count in observed_labels.items():
        fitness = fitness_by_label.get(label) if fitness_by_label else None
        success_count = (
            success_count_by_label.get(label) if success_count_by_label else None
        )
        prob = prob_by_label.get(label) if prob_by_label else None
        options.append((str(label), int(count), fitness, success_count, prob))

    # Sort: options WITH fitness by fitness descending; options WITHOUT fitness by count desc.
    with_fitness = sorted(
        [o for o in options if o[2] is not None],
        key=lambda o: (-o[2], -o[1], o[0]),  # type: ignore[index]
    )
    without_fitness = sorted(
        [o for o in options if o[2] is None],
        key=lambda o: (-o[1], o[0]),
    )
    sorted_options = with_fitness + without_fitness
    observed_label_set = {label for label, _, _, _, _ in sorted_options}
    remaining_legal_labels = [
        label for label in legal_labels if label not in observed_label_set
    ]

    if prob_by_label or fitness_by_label:
        lines = []
        if sorted_options:
            lines.append(
                "  observed labels (success mean fitness | current probability):"
            )
        else:
            lines.append(f"  observed labels: {no_observation_text}")
        for label, count, fitness, success_count, prob in sorted_options:
            if fitness is not None:
                n = success_count if success_count is not None else count
                fitness_part = (
                    f"{fitness:.3f} mean fitness ({n} success{'es' if n != 1 else ''})"
                )
            else:
                fitness_part = f"0 successes ({count} draw{'s' if count != 1 else ''})"
            prob_part = f"p={prob:.2f}" if prob is not None else ""
            entry = f"  - {label}: {fitness_part}"
            if prob_part:
                entry += f" | {prob_part}"
            lines.append(entry)
        if remaining_legal_labels:
            lines.append("  remaining legal labels (current probability):")
            for label in remaining_legal_labels:
                probability = prob_by_label.get(label) if prob_by_label else None
                entry = f"  - {label}: unobserved"
                if probability is not None:
                    entry += f" | p={probability:.2f}"
                lines.append(entry)
        return lines

    # Fallback: no fitness or probability data — simple count list.
    lines = [
        (
            (
                "  observed labels: "
                + ", ".join(
                    f"{label} ({count})" for label, count, _, _, _ in sorted_options
                )
            )
            if sorted_options
            else f"  observed labels: {no_observation_text}"
        )
    ]
    if remaining_legal_labels:
        lines.append("  remaining legal labels:")
        lines.extend(f"  - {label}" for label in remaining_legal_labels)
    return lines


def _render_numeric_summary_line(
    payload: dict[str, object], *, no_observation_text: str
) -> str:
    if not payload:
        return no_observation_text
    count = payload.get("count", 0)
    mean = payload.get("mean")
    minimum = payload.get("min")
    maximum = payload.get("max")
    return (
        f"count={count}, "
        f"mean={fmt_trace_number(mean) if isinstance(mean, (int, float)) else '—'}, "
        f"range=[{fmt_trace_number(minimum) if isinstance(minimum, (int, float)) else '—'}, "
        f"{fmt_trace_number(maximum) if isinstance(maximum, (int, float)) else '—'}]"
    )


def _render_numeric_outcome_line(payload: Mapping[str, object]) -> str | None:
    """Render the values drawn by successful vs failed evaluations, or None without draws."""

    if not payload:
        return None
    success_count = payload.get("success_count")
    failure_count = payload.get("failure_count")
    if not isinstance(success_count, int) or not isinstance(failure_count, int):
        raise HierarchicalStageValidationError(
            "Stage-3 numeric outcome summary is missing its counts.",
            details={"payload": dict(payload)},
        )
    if success_count == 0 and failure_count == 0:
        return None
    if success_count:
        successful = (
            f"successful draws: n={success_count}, range "
            f"{_render_value_range(payload.get('success_min'), payload.get('success_max'))}, "
            f"best fitness {_render_fitness(payload.get('best_fitness'))} at "
            f"{_render_value(payload.get('best_value'))}"
        )
    else:
        successful = "successful draws: none"
    if failure_count:
        failed = (
            f"failed draws: n={failure_count}, range "
            f"{_render_value_range(payload.get('failure_min'), payload.get('failure_max'))}"
        )
    else:
        failed = "failed draws: none"
    return f"{successful} | {failed}"


def _render_recent_numeric_values(recent_values: list[dict[str, object]]) -> str:
    values = [item.get("value") for item in recent_values[-3:]]
    rendered = [
        fmt_trace_number(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return ", ".join(rendered) if rendered else "none"


def _render_value(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return fmt_trace_number(value)


def _render_value_range(low: object, high: object) -> str:
    return f"[{_render_value(low)}, {_render_value(high)}]"


def _render_fitness(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return fmt_fitness(value)


def _render_boolean_summary_line(
    payload: dict[str, object], *, no_observation_text: str
) -> str:
    observed = payload.get("observed_values")
    if not isinstance(observed, dict) or not observed:
        return no_observation_text
    return ", ".join(
        f"{label} ({count})"
        for label, count in sorted(
            observed.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
    )
