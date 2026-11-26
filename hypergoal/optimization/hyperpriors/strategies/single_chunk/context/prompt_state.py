"""Prompt-state helpers for the single-chunk Hyperpriors strategy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    ActionTarget,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.context.algorithm_prompt_metadata import (
    render_algorithm_prompt_metadata_lines,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_algorithm_summaries,
    build_parameter_evidence_projection,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    filter_prior_realized_effects_lines,
    fmt_numeric_value,
    fmt_probability,
    render_delta_lines,
    render_pipeline_trace_line,
    render_recent_fragment,
    render_trajectory_lines,
    should_render_delta_block,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
)
from hypergoal.optimization.sampling.model import ProbabilityModel

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"


@dataclass(frozen=True, slots=True)
class CoarseSearchState:
    total_evaluations: int
    total_successes: int
    total_failures: int
    best_fitness: float | None
    mean_fitness: float | None
    generations_elapsed: int
    active_algorithm_count: int


def build_coarse_search_state(
    *,
    evidence_window: Sequence[PipelineEvidence],
    generation: int,
    surface: ActionSurfaceIndex,
) -> CoarseSearchState:
    values = [
        float(item.fitness[0])
        for item in evidence_window
        if item.fitness is not None and len(item.fitness) > 0
    ]
    active_algorithm_count = len(_global_algorithm_labels(surface))
    successes = sum(1 for item in evidence_window if item.is_success)
    failures = len(evidence_window) - successes
    return CoarseSearchState(
        total_evaluations=len(evidence_window),
        total_successes=successes,
        total_failures=failures,
        best_fitness=max(values) if values else None,
        mean_fitness=(sum(values) / len(values)) if values else None,
        generations_elapsed=max(0, int(generation)),
        active_algorithm_count=active_algorithm_count,
    )


def render_coarse_search_state_text(coarse_state: CoarseSearchState) -> str:
    def _fmt_metric(value: float | None) -> str:
        if isinstance(value, (int, float)):
            return f"{float(value):.3f}"
        return "none"

    return "\n".join(
        (
            f"- total evaluations: {coarse_state.total_evaluations}",
            f"- successes: {coarse_state.total_successes}",
            f"- failures: {coarse_state.total_failures}",
            f"- best fitness: {_fmt_metric(coarse_state.best_fitness)}",
            f"- mean fitness: {_fmt_metric(coarse_state.mean_fitness)}",
            f"- generations elapsed: {coarse_state.generations_elapsed}",
            f"- active algorithms: {coarse_state.active_algorithm_count}",
        )
    )


def render_algorithm_cards_text(
    *,
    surface: ActionSurfaceIndex,
    base_model: ProbabilityModel,
    evidence_window: Sequence[PipelineEvidence],
) -> str:
    algorithms = _global_algorithm_labels(surface)
    if not algorithms:
        return "No visible algorithm targets."
    summaries = {
        item["algorithm_id"]: item
        for item in build_algorithm_summaries(
            evidence_window=tuple(evidence_window),
            cluster=_single_chunk_cluster(algorithms),
        )
        if isinstance(item, dict) and isinstance(item.get("algorithm_id"), str)
    }
    parameter_preview = _build_parameter_preview_by_algorithm(surface=surface)
    weights = _algorithm_weight_pairs(algorithms=algorithms, base_model=base_model)
    probabilities = _normalize(tuple(weight for _, weight in weights))
    cards: list[str] = []
    for (algorithm_id, weight), probability in zip(weights, probabilities, strict=True):
        summary = summaries.get(algorithm_id, {})
        evaluations = int(summary.get("evaluations", 0))
        lines = [
            f"=== Algorithm: {algorithm_id} ===",
            "Sampling state:",
            f"- node weight: {fmt_probability(weight)}",
            f"- current sampling probability: {fmt_probability(probability)}",
        ]
        metadata_lines = render_algorithm_prompt_metadata_lines(algorithm_id)
        if metadata_lines:
            lines.extend(
                (
                    "Model profile:",
                    *metadata_lines,
                )
            )
        lines.extend(
            [
                "Visible parameter families:",
                *_render_parameter_preview_lines(parameter_preview.get(algorithm_id)),
                "Recent trajectory:",
                *render_trajectory_lines(trajectory=summary.get("trajectory", ())),
            ]
        )
        if should_render_delta_block(summary.get("trajectory", ())):
            lines.extend(
                (
                    "Raw deltas:",
                    *render_delta_lines(
                        delta_mean_fitness=summary.get("delta_mean_fitness"),
                        delta_best_fitness=summary.get("delta_best_fitness"),
                        delta_success_rate=summary.get("delta_success_rate"),
                    ),
                )
            )
        lines.extend(
            (
                "Aggregate counts:",
                f"- evaluations: {evaluations}",
                f"- successes: {int(summary.get('successes', 0))}",
                f"- failures: {int(summary.get('failures', 0))}",
                "Failure pattern:",
            )
        )
        failure_modes = summary.get("failure_mode_counts")
        if isinstance(failure_modes, dict) and failure_modes:
            for mode, count in sorted(
                failure_modes.items(),
                key=lambda item: (-int(item[1]), str(item[0])),
            )[:5]:
                lines.append(f"- {mode}: {count}")
        else:
            lines.append("- none observed")
        lines.append("Representative outcomes:")
        traces = summary.get("outcome_traces")
        trace_list = traces if isinstance(traces, tuple | list) else ()
        if trace_list:
            for trace in trace_list[:4]:
                if isinstance(trace, Mapping):
                    lines.append("- " + render_pipeline_trace_line(trace))
        else:
            lines.append("- none")
        cards.append("\n".join(lines))
    return "\n\n".join(cards)


def render_algorithm_local_cards_text(
    *,
    surface: ActionSurfaceIndex,
    base_model: ProbabilityModel,
    evidence_window: Sequence[PipelineEvidence],
    prior_realized_effects_text: str,
) -> str:
    """Render one compact semantically local block per algorithm."""

    algorithms = _global_algorithm_labels(surface)
    if not algorithms:
        return "No visible algorithms in the current action surface."

    algorithm_summaries = {
        item["algorithm_id"]: item
        for item in build_algorithm_summaries(
            evidence_window=tuple(evidence_window),
            cluster=_single_chunk_cluster(algorithms),
        )
        if isinstance(item, dict) and isinstance(item.get("algorithm_id"), str)
    }
    weights = _algorithm_weight_pairs(algorithms=algorithms, base_model=base_model)
    probabilities = _normalize(tuple(weight for _, weight in weights))

    blocks: list[str] = []
    for (algorithm_id, weight), probability in zip(weights, probabilities, strict=True):
        summary = algorithm_summaries.get(algorithm_id, {})
        lines = [
            f"=== Algorithm: {algorithm_id} ===",
            f"Algorithm target handle: {algorithm_id}",
            "Sampling state:",
            f"- node weight: {fmt_probability(weight)}",
            f"- current sampling probability: {fmt_probability(probability)}",
        ]
        metadata_lines = render_algorithm_prompt_metadata_lines(algorithm_id)
        if metadata_lines:
            lines.extend(
                (
                    "Model profile:",
                    *metadata_lines,
                )
            )
        lines.extend(
            [
                "Recent trajectory:",
                *render_trajectory_lines(trajectory=summary.get("trajectory", ())),
            ]
        )
        if should_render_delta_block(summary.get("trajectory", ())):
            lines.extend(
                (
                    "Raw deltas:",
                    *render_delta_lines(
                        delta_mean_fitness=summary.get("delta_mean_fitness"),
                        delta_best_fitness=summary.get("delta_best_fitness"),
                        delta_success_rate=summary.get("delta_success_rate"),
                    ),
                )
            )
        lines.extend(
            (
                "Aggregate outcomes:",
                f"- evaluations: {int(summary.get('evaluations', 0))}",
                f"- successes: {int(summary.get('successes', 0))}",
                f"- failures: {int(summary.get('failures', 0))}",
                "Failure pattern:",
            )
        )
        failure_modes = summary.get("failure_mode_counts")
        if isinstance(failure_modes, Mapping) and failure_modes:
            for mode, count in sorted(
                failure_modes.items(),
                key=lambda item: (-int(item[1]), str(item[0])),
            )[:5]:
                lines.append(f"- {mode}: {count}")
        else:
            lines.append("- none observed")

        lines.append("Representative outcomes:")
        traces = summary.get("outcome_traces")
        trace_list = traces if isinstance(traces, tuple | list) else ()
        if trace_list:
            for trace in trace_list[:4]:
                if isinstance(trace, Mapping):
                    lines.append("- " + render_pipeline_trace_line(trace))
        else:
            lines.append("- none")

        lines.append("Prior realized effects for this algorithm:")
        lines.extend(
            _indent_lines(
                filter_prior_realized_effects_lines(
                    prior_realized_effects_text=prior_realized_effects_text,
                    owner=algorithm_id,
                ),
                prefix="  ",
            )
        )
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def render_parameter_cards_text(
    *,
    surface: ActionSurfaceIndex,
    base_model: ProbabilityModel,
    evidence_window: Sequence[PipelineEvidence],
) -> str:
    algorithms = _global_algorithm_labels(surface)
    if not algorithms:
        return "No visible parameter targets."
    parameter_evidence = build_parameter_evidence_projection(
        evidence_window=tuple(evidence_window),
        surface=surface,
        eligible_algorithm_ids=tuple(algorithms),
    )
    summaries = {
        item["algorithm_id"]: item
        for item in build_algorithm_summaries(
            evidence_window=tuple(evidence_window),
            cluster=_single_chunk_cluster(algorithms),
        )
        if isinstance(item, dict) and isinstance(item.get("algorithm_id"), str)
    }
    grouped_targets = _group_targets_by_algorithm(surface=surface)
    blocks: list[str] = []
    for algorithm_id in algorithms:
        targets = grouped_targets.get(algorithm_id, [])
        summary = summaries.get(algorithm_id, {})
        local_projection = parameter_evidence.get("by_algorithm", {})
        local_payload = (
            local_projection.get(algorithm_id, {})
            if isinstance(local_projection, Mapping)
            else {}
        )
        local_items = local_payload.get("items")
        recent_items = local_items if isinstance(local_items, tuple | list) else ()
        lines = [
            f"=== Algorithm: {algorithm_id} ===",
            "Recent trajectory:",
            *render_trajectory_lines(
                trajectory=summary.get("trajectory", ()),
                indent="  ",
            ),
        ]
        if should_render_delta_block(summary.get("trajectory", ())):
            lines.extend(
                (
                    "Raw deltas:",
                    *render_delta_lines(
                        delta_mean_fitness=summary.get("delta_mean_fitness"),
                        delta_best_fitness=summary.get("delta_best_fitness"),
                        delta_success_rate=summary.get("delta_success_rate"),
                        indent="  ",
                    ),
                )
            )
        lines.append("Observed parameter patterns:")
        categorical_targets = [
            target for target in targets if isinstance(target, CategoricalTarget)
        ]
        if categorical_targets:
            lines.append("Categorical targets:")
            for target in categorical_targets:
                local_categorical = _summary_payload(
                    local_payload.get("categorical"), target.target
                )
                weights = base_model.get_categorical(
                    target.target, n_options=target.n_options
                )
                probabilities = _normalize(
                    weights or tuple(1.0 for _ in target.option_catalog)
                )
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, Mapping) and item.get("target") == target.target
                ][-3:]
                lines.append(f"- {target.target}")
                lines.extend(_render_categorical_observed_lines(local_categorical))
                lines.extend(
                    f"  - {option.label}: {fmt_probability(probability)}"
                    for option, probability in zip(
                        target.option_catalog, probabilities, strict=False
                    )
                    if option.label is not None
                )
                lines.append(
                    f"  recent values: {render_recent_fragment(list(recent_values))}"
                )
        numeric_targets = [
            target for target in targets if isinstance(target, NumericTarget)
        ]
        if numeric_targets:
            lines.append("Numeric targets:")
            for target in numeric_targets:
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, Mapping) and item.get("target") == target.target
                ][-3:]
                numeric_payload = _summary_payload(
                    local_payload.get("numeric"), target.target
                )
                prior = base_model.get_numeric(target.target)
                lines.extend(
                    (
                        f"- {target.target}",
                        f"  observed: {_render_numeric_summary_line(numeric_payload)}",
                        f"  current prior: {_render_numeric_prior_text(prior)}",
                        f"  recent values: {render_recent_fragment(list(recent_values))}",
                        "  legal mean range: "
                        f"[{fmt_numeric_value(target.bounds.mean_min)}, {fmt_numeric_value(target.bounds.mean_max)}]",
                        "  legal dev range: "
                        f"[{fmt_numeric_value(target.bounds.dev_min)}, {fmt_numeric_value(target.bounds.dev_max)}]",
                        "  legal clamp range: "
                        f"[{fmt_numeric_value(target.bounds.clamp_min)}, {fmt_numeric_value(target.bounds.clamp_max)}]",
                    )
                )
                warning = _render_collapsed_numeric_prior_warning(prior)
                if warning is not None:
                    lines.append(f"  {warning}")
        boolean_targets = [
            target for target in targets if isinstance(target, BooleanTarget)
        ]
        if boolean_targets:
            lines.append("Boolean targets:")
            for target in boolean_targets:
                recent_values = [
                    item
                    for item in recent_items
                    if isinstance(item, Mapping) and item.get("target") == target.target
                ][-3:]
                boolean_payload = _summary_payload(
                    local_payload.get("boolean"), target.target
                )
                prior = base_model.get_boolean(target.target)
                current_p_true = 0.5 if prior is None else float(prior)
                lines.extend(
                    (
                        f"- {target.target}",
                        f"  observed: {_render_boolean_summary_line(boolean_payload)}",
                        f"  current p_true: {fmt_probability(current_p_true)}",
                        f"  recent values: {render_recent_fragment(list(recent_values))}",
                        "  legal p_true range: "
                        f"[{fmt_probability(target.bounds.p_true_min)}, {fmt_probability(target.bounds.p_true_max)}]",
                    )
                )
                if current_p_true in {0.0, 1.0}:
                    lines.append(
                        "  WARNING: collapsed prior (p_true is a point mass) — use weak reopening moves only."
                    )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "No visible parameter targets."


def _single_chunk_cluster(algorithms: Sequence[str]) -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id="tier1.global",
        normalized_input_types=("single_chunk",),
        normalized_output_type="single_chunk",
        algorithm_ids=tuple(algorithms),
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=0,
        min_depth_to_end=0,
    )


def _global_algorithm_labels(surface: ActionSurfaceIndex) -> tuple[str, ...]:
    for target in surface.targets:
        if (
            isinstance(target, CategoricalTarget)
            and target.target == _GLOBAL_ALGORITHM_TARGET
        ):
            return tuple(
                option.label
                for option in target.option_catalog
                if option.label is not None
            )
    return ()


def _algorithm_weight_pairs(
    *,
    algorithms: Sequence[str],
    base_model: ProbabilityModel,
) -> tuple[tuple[str, float], ...]:
    return tuple(
        (algorithm_id, float(base_model.get_pipe_node_weight(algorithm_id) or 1.0))
        for algorithm_id in algorithms
    )


def _normalize(weights: Sequence[float]) -> tuple[float, ...]:
    total = sum(weights) or 1.0
    return tuple(float(weight) / float(total) for weight in weights)


def _group_targets_by_algorithm(
    *, surface: ActionSurfaceIndex
) -> dict[str, list[ActionTarget]]:
    grouped: dict[str, list[ActionTarget]] = {}
    for target in surface.targets:
        owner = _target_owner_algorithm(target)
        if owner is None:
            continue
        grouped.setdefault(owner, []).append(target)
    return grouped


def _target_owner_algorithm(target: ActionTarget) -> str | None:
    if target.target == _GLOBAL_ALGORITHM_TARGET or "_" not in target.target:
        return None
    return target.target.split("_", 1)[0]


def _build_parameter_preview_by_algorithm(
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
            preview["categorical"].append(local_name)
        elif isinstance(target, NumericTarget):
            preview["numeric"].append(local_name)
        elif isinstance(target, BooleanTarget):
            preview["boolean"].append(local_name)
    for preview in preview_by_algorithm.values():
        for key in ("categorical", "numeric", "boolean"):
            preview[key] = sorted(set(preview[key]))
    return preview_by_algorithm


def _render_parameter_preview_lines(
    preview: dict[str, list[str]] | None,
) -> list[str]:
    if preview is None:
        return ["- none visible"]
    lines: list[str] = []
    for label in ("categorical", "numeric", "boolean"):
        names = preview.get(label, [])
        if names:
            lines.append(f"- {label}: {', '.join(names)}")
    return lines or ["- none visible"]


def _render_local_parameter_name(*, owner: str, target: str) -> str:
    prefix = f"{owner}_"
    if target.startswith(prefix):
        return target[len(prefix) :]
    return target


def _summary_payload(payload: object, target: str) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        return {}
    item = payload.get(target)
    return item if isinstance(item, dict) else {}


def _render_categorical_observed_lines(payload: dict[str, object]) -> list[str]:
    observed = payload.get("observed_labels")
    if not isinstance(observed, Mapping) or not observed:
        return ["  observed labels: none"]
    labels = ", ".join(
        f"{label} ({count})"
        for label, count in sorted(
            observed.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )[:3]
    )
    return [f"  observed labels: {labels}"]


def _render_numeric_summary_line(payload: dict[str, object]) -> str:
    if not payload:
        return "none"
    count = payload.get("count", 0)
    mean = payload.get("mean")
    minimum = payload.get("min")
    maximum = payload.get("max")
    return (
        f"count={count}, "
        f"mean={fmt_numeric_value(mean) if isinstance(mean, (int, float)) else '—'}, "
        f"range=[{fmt_numeric_value(minimum) if isinstance(minimum, (int, float)) else '—'}, "
        f"{fmt_numeric_value(maximum) if isinstance(maximum, (int, float)) else '—'}]"
    )


def _render_boolean_summary_line(payload: dict[str, object]) -> str:
    observed = payload.get("observed_values")
    if not isinstance(observed, Mapping) or not observed:
        return "none"
    return ", ".join(
        f"{label} ({count})"
        for label, count in sorted(
            observed.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
    )


def _render_numeric_prior_text(prior: object | None) -> str:
    if prior is None:
        return "none"
    mean = getattr(prior, "mean", None)
    dev = getattr(prior, "dev", None)
    if all(isinstance(value, (int, float)) for value in (mean, dev)):
        return (
            f"mean={fmt_numeric_value(float(mean))}, "
            f"dev={fmt_numeric_value(float(dev))}"
        )
    return str(prior)


def _render_collapsed_numeric_prior_warning(prior: object | None) -> str | None:
    dev = getattr(prior, "dev", None)
    if not isinstance(dev, (int, float)):
        return None
    if float(dev) > 1e-6:
        return None
    return "WARNING: collapsed prior (dev=0.00) — current sampling is a point mass; widen dev to restore exploration."


def _render_algorithm_local_parameter_lines(
    *,
    targets: Sequence[ActionTarget],
    base_model: ProbabilityModel,
    local_payload: Mapping[str, object],
    recent_items: Sequence[object],
) -> list[str]:
    if not targets:
        return ["  - none visible"]

    lines: list[str] = []
    categorical_targets = [
        target for target in targets if isinstance(target, CategoricalTarget)
    ]
    if categorical_targets:
        lines.append("  Categorical parameters:")
        for target in categorical_targets:
            payload = _summary_payload(local_payload.get("categorical"), target.target)
            recent_values = [
                item
                for item in recent_items
                if isinstance(item, Mapping) and item.get("target") == target.target
            ][-3:]
            weights = base_model.get_categorical(
                target.target, n_options=target.n_options
            )
            probabilities = _normalize(
                weights or tuple(1.0 for _ in target.option_catalog)
            )
            fitness_by_label = _summary_payload(
                local_payload.get("categorical_fitness"), target.target
            )
            success_count_by_label = _summary_payload(
                local_payload.get("categorical_fitness_counts"), target.target
            )
            lines.extend(
                (
                    f"  - target: {target.target}",
                    "    kind: categorical",
                    "    legal labels: "
                    + ", ".join(
                        option.label
                        for option in target.option_catalog
                        if option.label is not None
                    ),
                    "    " + _render_categorical_observed_line(payload),
                    "    current probabilities:",
                )
            )
            lines.extend(
                f"      - {option.label}: {fmt_probability(probability)}"
                for option, probability in zip(
                    target.option_catalog, probabilities, strict=False
                )
                if option.label is not None
            )
            fitness_line = _render_categorical_fitness_line(
                fitness_by_label=fitness_by_label,
                success_count_by_label=success_count_by_label,
            )
            if fitness_line is not None:
                lines.append(f"    {fitness_line}")
            lines.append(
                f"    recent values: {render_recent_fragment(list(recent_values))}"
            )

    numeric_targets = [
        target for target in targets if isinstance(target, NumericTarget)
    ]
    if numeric_targets:
        lines.append("  Numeric parameters:")
        for target in numeric_targets:
            recent_values = [
                item
                for item in recent_items
                if isinstance(item, Mapping) and item.get("target") == target.target
            ][-3:]
            numeric_payload = _summary_payload(
                local_payload.get("numeric"), target.target
            )
            prior = base_model.get_numeric(target.target)
            lines.extend(
                (
                    f"  - target: {target.target}",
                    "    kind: numeric",
                    f"    observed: {_render_numeric_summary_line(numeric_payload)}",
                    f"    current prior: {_render_numeric_prior_text(prior)}",
                    f"    recent values: {render_recent_fragment(list(recent_values))}",
                    "    legal mean range: "
                    f"[{fmt_numeric_value(target.bounds.mean_min)}, {fmt_numeric_value(target.bounds.mean_max)}]",
                    "    legal dev range: "
                    f"[{fmt_numeric_value(target.bounds.dev_min)}, {fmt_numeric_value(target.bounds.dev_max)}]",
                    "    legal clamp range: "
                    f"[{fmt_numeric_value(target.bounds.clamp_min)}, {fmt_numeric_value(target.bounds.clamp_max)}]",
                )
            )
            warning = _render_collapsed_numeric_prior_warning(prior)
            if warning is not None:
                lines.append(f"    {warning}")

    boolean_targets = [
        target for target in targets if isinstance(target, BooleanTarget)
    ]
    if boolean_targets:
        lines.append("  Boolean parameters:")
        for target in boolean_targets:
            recent_values = [
                item
                for item in recent_items
                if isinstance(item, Mapping) and item.get("target") == target.target
            ][-3:]
            boolean_payload = _summary_payload(
                local_payload.get("boolean"), target.target
            )
            prior = base_model.get_boolean(target.target)
            current_p_true = 0.5 if prior is None else float(prior)
            lines.extend(
                (
                    f"  - target: {target.target}",
                    "    kind: boolean",
                    f"    observed: {_render_boolean_summary_line(boolean_payload)}",
                    f"    current p_true: {fmt_probability(current_p_true)}",
                    f"    recent values: {render_recent_fragment(list(recent_values))}",
                    "    legal p_true range: "
                    f"[{fmt_probability(target.bounds.p_true_min)}, {fmt_probability(target.bounds.p_true_max)}]",
                )
            )
            if current_p_true in {0.0, 1.0}:
                lines.append(
                    "    WARNING: collapsed prior (p_true is a point mass) — use weak reopening moves only."
                )

    return lines or ["  - none visible"]


def _render_categorical_observed_line(payload: dict[str, object]) -> str:
    observed = payload.get("observed_labels")
    if not isinstance(observed, Mapping) or not observed:
        return "observed labels: none"
    labels = ", ".join(
        f"{label} ({count})"
        for label, count in sorted(
            observed.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )[:3]
    )
    return f"observed labels: {labels}"


def _render_categorical_fitness_line(
    *,
    fitness_by_label: dict[str, object],
    success_count_by_label: dict[str, object],
) -> str | None:
    if not fitness_by_label:
        return None
    ranked_labels: list[str] = []
    for label, fitness in fitness_by_label.items():
        count = success_count_by_label.get(label)
        if not isinstance(fitness, (int, float)) or not isinstance(count, (int, float)):
            continue
        ranked_labels.append(
            f"{label}={fmt_numeric_value(float(fitness))} (n={int(count)})"
        )
    if not ranked_labels:
        return None
    return "successful label fitness: " + ", ".join(sorted(ranked_labels))


def _indent_lines(lines: Sequence[str], *, prefix: str) -> list[str]:
    return [prefix + line if line else prefix.rstrip() for line in lines]
