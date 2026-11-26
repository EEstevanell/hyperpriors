"""Shared formatting helpers for hierarchical surface text renderers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Literal

from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    format_signed_change,
    format_trajectory_bin,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.nested_components import (
    NestedComponentPlacement,
    component_payload,
    nested_component_placements,
    recorded_pipeline_steps,
    selector_gate_state,
)

_FAILURE_ATTRIBUTION_ENTRY_LIMIT = 5


def fmt_probability(value: float) -> str:
    return f"{float(value):.2f}"


def fmt_fitness(value: float) -> str:
    return f"{float(value):.3f}"


def fmt_numeric_value(value: float | int) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        return str(value)
    absolute = abs(numeric)
    if absolute == 0.0:
        return "0.00"
    if absolute < 0.01:
        return f"{numeric:.1e}"
    if isinstance(value, int):
        return str(value)
    return f"{numeric:.2f}"


def fmt_trace_number(value: float | int) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        return str(value)
    if numeric.is_integer() and abs(numeric) >= 1.0:
        return str(int(numeric))
    return f"{numeric:.3g}"


def fmt_recent_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return fmt_numeric_value(value)
    return str(value)


def render_recent_fragment(recent_values: list[dict[str, object]]) -> str:
    if not recent_values:
        return "none"
    values = ", ".join(
        fmt_recent_value(item.get("value")) for item in recent_values[-3:]
    )
    return values or "none"


def render_recent_label_fragment(recent_values: list[dict[str, object]]) -> str:
    """Render recent categorical draws by option label, not by option index.

    No draws render as ``—``, which cannot be confused with an option labelled ``None``.
    """

    values = ", ".join(
        str(item["label"])
        if isinstance(item.get("label"), str)
        else fmt_recent_value(item.get("value"))
        for item in recent_values[-3:]
    )
    return values or "—"


def render_optional_metric(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}"
    return "—"


def fmt_delta(value: object, *, precision: int = 3) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    numeric = float(value)
    sign = "+" if numeric > 0 else ""
    return f"{sign}{numeric:.{precision}f}"


def render_optional_int(value: int | None) -> str:
    return "unknown" if value is None else str(value)


def first_fitness_value(fitness: object) -> float | None:
    if not isinstance(fitness, tuple | list) or len(fitness) == 0:
        return None
    first = fitness[0]
    if not isinstance(first, (int, float)):
        return None
    return float(first)


def trace_generation(trace: Mapping[str, object]) -> int:
    generation = trace.get("generation")
    return int(generation) if isinstance(generation, int) else -1


def trace_status(trace: Mapping[str, object]) -> str:
    status = trace.get("status")
    return status if isinstance(status, str) else "UNKNOWN"


def trace_sort_key(trace: Mapping[str, object]) -> tuple[int, int, float, str]:
    status = trace_status(trace)
    return (
        -trace_generation(trace),
        0 if status == "SUCCESS" else 1,
        -(first_fitness_value(trace.get("fitness")) or float("-inf")),
        status,
    )


def render_pipeline_trace_line(
    trace: Mapping[str, object],
    *,
    owner: str | None = None,
    stage2_input_signature: str | None = None,
    local_view: str = "generic",
) -> str:
    generation = trace_generation(trace)
    status = trace_status(trace)
    if status == "SUCCESS":
        prefix = "success"
        fitness = first_fitness_value(trace.get("fitness"))
        if fitness is not None:
            prefix = f"{prefix}, fitness={fmt_fitness(fitness)}"
    else:
        prefix = f"failure ({status}, {_render_failure_cause(trace)})"
    pipeline_repr = _render_local_pipeline(
        trace,
        owner=owner,
        stage2_input_signature=stage2_input_signature,
        local_view=local_view,
    )
    return f"gen {generation}: {prefix}, pipeline={pipeline_repr}"


def render_outcome_trace_lines(
    *,
    owner: str,
    evidence_list: tuple[object, ...] | list[object],
    max_rendered_traces: int,
) -> list[str]:
    traces_by_evaluation: dict[str, dict[str, object]] = {}
    for item in evidence_list:
        if not isinstance(item, dict):
            continue
        evaluation_id = item.get("evaluation_id")
        if not isinstance(evaluation_id, str):
            continue
        owner_algorithm = item.get("owner_algorithm")
        resolved_owner = owner_algorithm if isinstance(owner_algorithm, str) else None
        if resolved_owner != owner:
            continue
        trace = traces_by_evaluation.setdefault(
            evaluation_id,
            {
                "generation": item.get("generation"),
                "status": item.get("status"),
                "fitness": item.get("fitness"),
                "pipeline_repr": item.get("pipeline_repr"),
            },
        )
        if trace.get("pipeline_repr") is None:
            trace["pipeline_repr"] = item.get("pipeline_repr")
    traces = list(traces_by_evaluation.values())
    if not traces:
        return []
    lines = ["Outcome traces (this algorithm, this cluster):"]
    sorted_traces = sorted(traces, key=trace_sort_key)
    rendered_traces = sorted_traces[:max_rendered_traces]
    for trace in rendered_traces:
        lines.append(f"  - {render_pipeline_trace_line(trace)}")
    omitted_count = len(sorted_traces) - len(rendered_traces)
    if omitted_count > 0:
        lines.append(f"  - ... {omitted_count} more traces omitted by trace budget.")
    return lines


def _render_failure_cause(trace: Mapping[str, object]) -> str:
    return _failure_detail(trace, status=None) or "pipeline-level cause unknown"


def _compact_trace_text(value: object, *, max_length: int = 120) -> str | None:
    if not isinstance(value, str):
        return None
    compact = " ".join(value.split()).strip()
    if not compact:
        return None
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3].rstrip() + "..."


def render_trajectory_lines(
    *,
    trajectory: tuple[object, ...] | list[object],
    max_bins: int | None = 3,
    indent: str = "",
) -> list[str]:
    """Render the last ``max_bins`` trajectory bins (every bin with None), one per line."""

    if not trajectory:
        return [f"{indent}- none"]
    bins = list(trajectory) if max_bins is None else list(trajectory)[-max_bins:]
    lines = [
        f"{indent}- {format_trajectory_bin(payload)}"
        for payload in bins
        if isinstance(payload, Mapping)
    ]
    return lines or [f"{indent}- none"]


def render_delta_lines(
    *,
    delta_mean_fitness: object,
    delta_best_fitness: object,
    delta_success_rate: object,
    indent: str = "",
) -> list[str]:
    """Render window deltas in the single-chunk wording (hierarchical: `render_change_lines`)."""

    return [
        f"{indent}- mean fitness over window: {fmt_delta(delta_mean_fitness)}",
        f"{indent}- best fitness over window: {fmt_delta(delta_best_fitness)}",
        f"{indent}- success rate over window: {fmt_delta(delta_success_rate, precision=2)}",
    ]


def render_change_lines(
    *,
    trajectory: tuple[object, ...] | list[object],
    delta_mean_fitness: object,
    delta_best_fitness: object,
    delta_success_rate: object,
    indent: str = "",
) -> list[str]:
    """Render trajectory deltas labelled with the two generations they compare.

    The deltas compare the first and last bins of ``trajectory``; guard calls with
    `should_render_delta_block`.

    Raises:
        ValueError: If ``trajectory`` has fewer than two bins.
    """

    bins = [item for item in trajectory if isinstance(item, Mapping)]
    if len(bins) < 2:
        raise ValueError(
            "render_change_lines needs at least two trajectory bins; "
            "guard the call with should_render_delta_block()."
        )
    scope = f"(gen {bins[0].get('generation')} → gen {bins[-1].get('generation')})"
    return [
        f"{indent}- change in mean fitness {scope}: "
        f"{format_signed_change(delta_mean_fitness)}",
        f"{indent}- change in best fitness {scope}: "
        f"{format_signed_change(delta_best_fitness)}",
        f"{indent}- change in success rate {scope}: "
        f"{format_signed_change(delta_success_rate, precision=2)}",
    ]


def should_render_delta_block(
    trajectory: tuple[object, ...] | list[object],
) -> bool:
    informative_bins = [
        item
        for item in trajectory
        if isinstance(item, Mapping) and item.get("evaluations") not in {None, 0}
    ]
    return len(informative_bins) >= 2


def _render_local_pipeline(
    trace: Mapping[str, object],
    *,
    owner: str | None,
    stage2_input_signature: str | None,
    local_view: str,
) -> str:
    if local_view in {"stage2", "stage3"} and owner is not None:
        return _render_owner_view(
            trace, owner=owner, with_upstream=local_view == "stage3"
        )

    steps = _pipeline_steps(trace)
    if steps:
        return " -> ".join(steps)
    pipeline_repr = trace.get("pipeline_repr")
    if not isinstance(pipeline_repr, str) or not pipeline_repr:
        return "pipeline unavailable"
    return pipeline_repr


def _render_owner_view(
    trace: Mapping[str, object],
    *,
    owner: str,
    with_upstream: bool,
) -> str:
    """Render the part of a recorded pipeline that shows the owner algorithm.

    A top-level owner is shown as its own step (preceded by the upstream step when
    ``with_upstream``); a nested owner is shown inside its host step. Gated-off nested
    components are marked inactive and their parameters omitted.
    """

    steps = _pipeline_steps(trace, render_step=_render_gated_pipeline_step)
    if not steps:
        return "pipeline unavailable"
    owner_index = _owner_step_index(steps, owner=owner)
    if owner_index is not None:
        if not with_upstream or owner_index == 0:
            return steps[owner_index]
        return f"{steps[owner_index - 1]} -> {steps[owner_index]}"
    nested_view = _render_nested_owner_view(trace, owner=owner)
    if nested_view is None:
        return f"{owner} step not found in recorded pipeline"
    return nested_view


def _render_nested_owner_view(
    trace: Mapping[str, object],
    *,
    owner: str,
) -> str | None:
    """Render ``Host[gate=…, selector=Owner(...)] -> ... -> LastStep`` for a nested owner."""

    pipeline_json = trace.get("pipeline_json")
    placement = _owner_placement(pipeline_json, owner=owner)
    if placement is None:
        return None
    if placement.gate_open:
        component = _render_gated_component(owner, placement.component_params)
    else:
        component = f"{owner} (inactive: {placement.gate}=false)"
    fragments = [f"{placement.selector}={component}"]
    if placement.gate is not None:
        gate_value = "true" if placement.gate_open else "false"
        fragments.insert(0, f"{placement.gate}={gate_value}")
    host_view = f"{placement.host_id}[{', '.join(fragments)}]"

    algorithms = recorded_pipeline_steps(pipeline_json)
    downstream = len(algorithms) - 1 - placement.host_step_index
    if downstream == 0:
        return host_view
    last_step = _pipeline_step_name(algorithms[-1])
    if downstream == 1:
        return f"{host_view} -> {last_step}"
    return f"{host_view} -> ... -> {last_step}"


def _owner_placement(
    pipeline_json: object,
    *,
    owner: str,
) -> NestedComponentPlacement | None:
    """Return the placement that represents a nested owner: active first, then earliest."""

    placements = [
        placement
        for placement in nested_component_placements(pipeline_json)
        if placement.component_id == owner
    ]
    if not placements:
        return None
    return min(placements, key=lambda item: (not item.active, item.host_step_index))


def _pipeline_step_name(step: Mapping[str, object]) -> str:
    raw_name = step.get("name")
    return (
        str(raw_name).split(".")[-1]
        if isinstance(raw_name, str) and raw_name
        else "UnknownStep"
    )


def _render_pipeline_step(step: Mapping[str, object]) -> str:
    name = _pipeline_step_name(step)
    params = step.get("params")
    if not isinstance(params, Mapping) or not params:
        return f"{name}()"
    fragments = [f"{key}={_render_trace_value(params[key])}" for key in sorted(params)]
    return f"{name}({', '.join(fragments)})"


def _render_gated_pipeline_step(step: Mapping[str, object]) -> str:
    """Render a step like `_render_pipeline_step`, marking gated-off nested components."""

    name = _pipeline_step_name(step)
    params = step.get("params")
    if not isinstance(params, Mapping):
        return f"{name}()"
    return _render_gated_component(name, params)


def _render_gated_component(name: str, params: Mapping[str, object]) -> str:
    if not params:
        return f"{name}()"
    fragments: list[str] = []
    for key in sorted(params):
        value = params[key]
        payload = component_payload(value)
        if payload is None:
            fragments.append(f"{key}={_render_trace_value(value)}")
            continue
        component, component_params = payload
        gate, gate_open = selector_gate_state(host_id=name, params=params, selector=key)
        if gate_open:
            fragments.append(
                f"{key}={_render_gated_component(component, component_params)}"
            )
        else:
            fragments.append(f"{key}={component} (inactive: {gate}=false)")
    return f"{name}({', '.join(fragments)})"


def _pipeline_steps(
    trace: Mapping[str, object],
    *,
    render_step: Callable[[Mapping[str, object]], str] = _render_pipeline_step,
) -> list[str]:
    pipeline_json = trace.get("pipeline_json")
    if isinstance(pipeline_json, Mapping):
        algorithms = pipeline_json.get("algorithms")
        if isinstance(algorithms, Sequence) and not isinstance(
            algorithms, (str, bytes)
        ):
            rendered = [
                render_step(item) for item in algorithms if isinstance(item, Mapping)
            ]
            if rendered:
                return rendered
    pipeline_repr = trace.get("pipeline_repr")
    if isinstance(pipeline_repr, str) and pipeline_repr:
        return [
            segment.strip() for segment in pipeline_repr.split("->") if segment.strip()
        ]
    return []


def _render_trace_value(value: object) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return fmt_trace_number(value)
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "[" + ", ".join(_render_trace_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        algorithm_name = value.get("algorithm")
        params = value.get("params")
        if isinstance(algorithm_name, str) and isinstance(params, Mapping):
            name = algorithm_name.split(".")[-1]
            if params:
                rendered_params = ", ".join(
                    f"{key}={_render_trace_value(params[key])}"
                    for key in sorted(params)
                )
                return f"{name}({rendered_params})"
            return f"{name}()"
        class_name = value.get("class")
        if isinstance(class_name, str):
            return class_name.split(".")[-1]
        items = ", ".join(
            f"{key}={_render_trace_value(item)}" for key, item in sorted(value.items())
        )
        return "{" + items + "}"
    return str(value)


def filter_prior_realized_effects_lines(
    *,
    prior_realized_effects_text: str,
    owner: str,
) -> list[str]:
    """Filter a global realized-effects blob to lines belonging to one algorithm.

    Returns a list ready for indented rendering inside an algorithm card.
    The first line of the blob is the generation header; subsequent lines are
    ``- {target}: ...`` entries.  Only lines whose target starts with
    ``{owner}_`` are kept.
    """
    if not prior_realized_effects_text.strip():
        return ["No prior generation effects available."]
    lines = [
        line.rstrip()
        for line in prior_realized_effects_text.splitlines()
        if line.strip()
    ]
    if len(lines) <= 1:
        return [prior_realized_effects_text.strip()]
    matched = [
        line.strip()
        for line in lines[1:]
        if line.strip().startswith(f"- {owner}_")
        or line.strip().startswith(f"- __ALGORITHM_GLOBAL__={owner}:")
    ]
    if not matched:
        return ["No prior generation effects recorded for this algorithm."]
    return [_render_local_prior_effects_header(lines[0]), *matched]


def _render_local_prior_effects_header(header_line: str) -> str:
    match = re.search(r"\((gen \d+)\)", header_line)
    if match is not None:
        return f"Prior generation ({match.group(1)}) local realized effects:"
    return "Prior generation local realized effects for this algorithm:"


def _owner_step_index(steps: list[str], *, owner: str) -> int | None:
    for index in range(len(steps) - 1, -1, -1):
        if steps[index].startswith(f"{owner}("):
            return index
    return None


@dataclass(frozen=True, slots=True)
class _AttributionEntry:
    status: str
    algorithm: str
    count: int


def render_failure_attribution_text(
    attribution: object,
    *,
    own_label: str,
    self_algorithm: str | None,
) -> str | None:
    """Render a ``failure_attribution`` projection as ``raised in …`` segments.

    ``own_label`` names the steps the card is about. With ``self_algorithm`` (an
    algorithm card), failures raised by that algorithm show no name and the other
    entries of its own step name the nested component that raised them; without it (a
    cluster card), every entry names the algorithm that raised. Failures raised by
    another algorithm inside a nested owner's host step form their own segment. Each
    segment lists at most `_FAILURE_ATTRIBUTION_ENTRY_LIMIT` entries and counts the
    rest. Returns None when there are no failures.

    Raises:
        ValueError: If ``attribution`` is not a ``failure_attribution`` projection.
    """

    if not isinstance(attribution, Mapping):
        raise ValueError(
            f"Failure attribution must be a mapping (got {attribution!r}); project it "
            "with attribute_failures=True."
        )
    own = _attribution_entries(attribution, "own")
    host = _attribution_entries(attribution, "host")
    other = _attribution_entries(attribution, "other")
    unknown = _attribution_status_counts(attribution, "unknown")
    not_recorded = _attribution_status_counts(attribution, "not_recorded")

    segments: list[str] = []
    if own or host or other:
        own_text = _render_limited_entries(
            [
                _render_own_attribution_entry(entry, self_algorithm=self_algorithm)
                for entry in own
            ]
        )
        segments.append(f"raised in {own_label}: {own_text or 'none'}")
    for label, entries in (("host step", host), ("another step", other)):
        if entries:
            segments.append(
                f"raised in {label}: "
                + _render_limited_entries(
                    [
                        f"{entry.status} {entry.count} ({entry.algorithm})"
                        for entry in entries
                    ]
                )
            )
    if unknown:
        segments.append(f"raising step unknown: {_render_status_counts(unknown)}")
    if not_recorded:
        segments.append(
            f"raising step not recorded: {_render_status_counts(not_recorded)}"
        )
    return " | ".join(segments) if segments else None


def render_top_failure_message_line(entries: object, *, scope: str) -> str | None:
    """Render the first (most frequent) ``top_failure_messages`` entry as one line.

    Returns None when there are no failure messages.

    Raises:
        ValueError: If ``entries`` is not a ``top_failure_messages`` projection.
    """

    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ValueError(f"Top failure messages must be a sequence (got {entries!r}).")
    if not entries:
        return None
    entry = entries[0]
    status = entry.get("status") if isinstance(entry, Mapping) else None
    count = entry.get("count") if isinstance(entry, Mapping) else None
    if (
        not isinstance(entry, Mapping)
        or not isinstance(status, str)
        or not isinstance(count, int)
        or isinstance(count, bool)
    ):
        raise ValueError(f"Malformed top failure message entry: {entry!r}.")
    label, _ = _raising_view(entry.get("raising"))
    message = _compact_trace_text(entry.get("message"))
    detail = f": {message}" if message else ""
    return f"Top failure message ({scope}): {status} {count}, {label}{detail}"


def render_hierarchical_trace_line(
    trace: Mapping[str, object],
    *,
    owner: str,
    local_view: Literal["stage2", "stage3"],
) -> str:
    """Render one Stage-2/Stage-3 outcome trace, naming the step that raised a failure.

    Successes render as `render_pipeline_trace_line`. A Stage-3 failure shows the whole
    pipeline with full parameters for the owner's step and the raising step.

    Raises:
        ValueError: If a failure trace carries no valid ``raising`` payload.
    """

    status = trace_status(trace)
    if status == "SUCCESS":
        return render_pipeline_trace_line(trace, owner=owner, local_view=local_view)
    if "raising" not in trace:
        raise ValueError(
            "Failure trace has no 'raising' payload; project it with "
            "attribute_failures=True."
        )
    label, raising_index = _raising_view(trace["raising"])
    detail = _failure_detail(trace, status=status)
    cause = f"{label}: {detail}" if detail else label
    pipeline = (
        _render_failure_pipeline(trace, owner=owner, raising_index=raising_index)
        if local_view == "stage3"
        else _render_owner_view(trace, owner=owner, with_upstream=False)
    )
    return f"gen {trace_generation(trace)}: failure ({status}, {cause}), pipeline={pipeline}"


def _attribution_entries(
    attribution: Mapping[str, object],
    key: Literal["own", "host", "other"],
) -> list[_AttributionEntry]:
    raw_entries = attribution.get(key)
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
        raise ValueError(f"Failure attribution {key!r} must be a list of entries.")
    entries: list[_AttributionEntry] = []
    for raw in raw_entries:
        if not isinstance(raw, Mapping):
            raise ValueError(f"Malformed failure attribution entry: {raw!r}.")
        status, algorithm, count = (
            raw.get("status"),
            raw.get("algorithm"),
            raw.get("count"),
        )
        if (
            not isinstance(status, str)
            or not isinstance(algorithm, str)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count <= 0
        ):
            raise ValueError(f"Malformed failure attribution entry: {raw!r}.")
        entries.append(
            _AttributionEntry(status=status, algorithm=algorithm, count=count)
        )
    return entries


def _attribution_status_counts(
    attribution: Mapping[str, object],
    key: Literal["unknown", "not_recorded"],
) -> list[tuple[str, int]]:
    raw_counts = attribution.get(key)
    if not isinstance(raw_counts, Mapping) or not all(
        isinstance(status, str)
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count > 0
        for status, count in raw_counts.items()
    ):
        raise ValueError(
            f"Failure attribution {key!r} must map statuses to positive counts "
            f"(got {raw_counts!r})."
        )
    return sorted(raw_counts.items(), key=lambda item: (-item[1], item[0]))


def _render_status_counts(counts: list[tuple[str, int]]) -> str:
    return _render_limited_entries([f"{status} {count}" for status, count in counts])


def _render_limited_entries(entries: list[str]) -> str:
    """Join at most `_FAILURE_ATTRIBUTION_ENTRY_LIMIT` entries, counting the rest."""

    shown = entries[:_FAILURE_ATTRIBUTION_ENTRY_LIMIT]
    omitted = len(entries) - len(shown)
    if omitted > 0:
        shown.append(f"+{omitted} more")
    return ", ".join(shown)


def _render_own_attribution_entry(
    entry: _AttributionEntry, *, self_algorithm: str | None
) -> str:
    counted = f"{entry.status} {entry.count}"
    if self_algorithm is None:
        return f"{counted} ({entry.algorithm})"
    if entry.algorithm == self_algorithm:
        return counted
    # Own failures raised by another algorithm come from a component nested in the
    # card's own (top-level) step.
    return f"{counted} (in nested {entry.algorithm})"


def _raising_view(raising: object) -> tuple[str, int | None]:
    """Return the ``raised in …`` label of a raising payload and the raising step index."""

    status = raising.get("status") if isinstance(raising, Mapping) else None
    if status == "unknown":
        return "raising step unknown", None
    if status == "not_recorded":
        return "raising step not recorded", None
    if status == "raised" and isinstance(raising, Mapping):
        index, step, algorithm = (
            raising.get("index"),
            raising.get("step"),
            raising.get("algorithm"),
        )
        if (
            isinstance(index, int)
            and not isinstance(index, bool)
            and index >= 0
            and isinstance(step, str)
            and step
            and isinstance(algorithm, str)
            and algorithm
        ):
            if algorithm == step:
                return f"raised in {step}", index
            return f"raised in {algorithm} inside {step}", index
    raise ValueError(f"Malformed raising-step payload: {raising!r}.")


def _failure_detail(trace: Mapping[str, object], *, status: str | None) -> str | None:
    """Return the failure message, prefixed by its error type when that adds information.

    The error type adds nothing when the message already contains it, or when it repeats
    the failure ``status`` (pass None to always keep it).
    """

    message = _compact_trace_text(trace.get("error_message"))
    error_type = _compact_trace_text(trace.get("error_type"))
    if (
        error_type is None
        or error_type == status
        or (message is not None and error_type.lower() in message.lower())
    ):
        return message
    return f"{error_type}: {message}" if message else error_type


def _render_failure_pipeline(
    trace: Mapping[str, object],
    *,
    owner: str,
    raising_index: int | None,
) -> str:
    """Render every step of a failed pipeline, expanding the owner's and the raising step.

    The owner's step is its own top-level step or, for a nested owner, its host step.
    Other steps show only their name: ``Name()`` without parameters, ``Name(...)`` with.
    """

    pipeline_json = trace.get("pipeline_json")
    records = recorded_pipeline_steps(pipeline_json)
    if not records:
        return _render_local_pipeline(
            trace, owner=None, stage2_input_signature=None, local_view="generic"
        )
    compact = [_render_compact_pipeline_step(record) for record in records]
    owner_index = _owner_step_index(compact, owner=owner)
    if owner_index is None:
        placement = _owner_placement(pipeline_json, owner=owner)
        owner_index = None if placement is None else placement.host_step_index
    expanded = {owner_index, raising_index}
    return " -> ".join(
        _render_gated_pipeline_step(record) if index in expanded else compact[index]
        for index, record in enumerate(records)
    )


def _render_compact_pipeline_step(step: Mapping[str, object]) -> str:
    params = step.get("params")
    suffix = "(...)" if isinstance(params, Mapping) and params else "()"
    return f"{_pipeline_step_name(step)}{suffix}"
