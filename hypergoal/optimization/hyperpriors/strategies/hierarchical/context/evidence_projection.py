"""Stage-scoped evidence projections for hierarchical hyperpriors."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import logging
import re

from hypergoal.core.registry import get_registry
from hypergoal.optimization.evidence import RaisingAttribution, raising_attribution
from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.categorical_catalog import (
    option_label_by_idx,
    uses_sparse_option_indices,
)
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    BooleanTarget,
    CategoricalTarget,
    NumericTarget,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.nested_components import (
    NO_NESTED_ACTIVITY,
    nested_activity,
    nested_component_placements,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
)

logger = logging.getLogger(__name__)

_PIPELINE_ALGORITHM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\(")
_SYMBOL_TRACE_LABEL_RE = re.compile(
    r"^Symbol\(name=(?P<quote>['\"])" r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)\)$"
)
_NESTED_ALGORITHM_SCAN_DEPTH = 2
_FAILURE_MESSAGE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_TOP_FAILURE_MESSAGE_LIMIT = 1
_NO_COMPLETED_GENERATIONS_TEXT = "No completed generations yet."
_NO_WINDOW_EVALUATIONS_TEXT = "no evaluations in this window"


def algorithms_in_pipeline_evidence(evidence: PipelineEvidence) -> tuple[str, ...]:
    """Return canonical algorithm names present in one evaluated pipeline."""

    registry_names = set(get_registry().keys())
    structured_names = set(
        _algorithm_names_from_pipeline_json(
            evidence.pipeline_json,
            registry_names=registry_names,
        )
    )
    names = set(structured_names)
    if not names:
        names.update(_PIPELINE_ALGORITHM_RE.findall(evidence.pipeline_repr))

    for event in _trace_events(evidence):
        label = event.get("label")
        label_name = _algorithm_name_from_trace_label(
            label,
            registry_names=registry_names,
        )
        if label_name is not None:
            names.add(label_name)
        handle = event.get("handle")
        if isinstance(handle, str):
            owner = _owner_algorithm(handle)
            if owner in registry_names:
                names.add(owner)
    return tuple(sorted(names))


def active_algorithms_in_pipeline_evidence(
    evidence: PipelineEvidence,
) -> tuple[str, ...]:
    """Return algorithms present in one pipeline, minus nested components gated off.

    A nested component whose selector gate was false is still recorded in the pipeline
    (and its parameters in the sampler trace) although it never ran.
    """

    inactive = nested_activity(evidence.pipeline_json).inactive_component_ids
    return tuple(
        name
        for name in algorithms_in_pipeline_evidence(evidence)
        if name not in inactive
    )


def generation_span(evidence: Iterable[PipelineEvidence]) -> tuple[int, int] | None:
    """Return the first and last generation present in ``evidence``, if any."""

    generations = [item.generation for item in evidence]
    if not generations:
        return None
    return min(generations), max(generations)


def format_generation_range(span: tuple[int, int] | None) -> str:
    """Render a generation span as ``gen a``, ``gens a–b`` or ``no completed gens``."""

    if span is None:
        return "no completed gens"
    first, last = span
    if first > last:
        raise ValueError(f"Generation span must be ordered (got {span!r}).")
    if first == last:
        return f"gen {first}"
    return f"gens {first}–{last}"


def format_signed_change(value: object, *, precision: int = 3) -> str:
    """Render a change with an explicit sign (``+0.052``, ``-0.05``, ``+0.000``).

    Values that round to zero render as ``+0``, never ``-0``; a missing value renders
    as ``—``.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    rounded = round(float(value), precision) + 0.0  # folds -0.0 into +0.0
    return f"{rounded:+.{precision}f}"


@dataclass(frozen=True, slots=True)
class GenerationEvaluationCounts:
    """Evaluations of one generation, in total and per algorithm that ran in them."""

    total: int
    by_algorithm: Mapping[str, int]

    def received(self, algorithm_id: str) -> int:
        """Return how many of the generation's evaluations ran ``algorithm_id``."""

        return self.by_algorithm.get(algorithm_id, 0)


def count_evaluations_by_generation(
    evidence: Iterable[PipelineEvidence],
) -> dict[int, GenerationEvaluationCounts]:
    """Count evaluations per generation, ordered by generation.

    An evaluation counts once for every algorithm present in its pipeline; nested
    components whose gate was off are not present (active presence).
    """

    totals: Counter[int] = Counter()
    by_algorithm: defaultdict[int, Counter[str]] = defaultdict(Counter)
    for item in evidence:
        totals[item.generation] += 1
        by_algorithm[item.generation].update(
            active_algorithms_in_pipeline_evidence(item)
        )
    return {
        generation: GenerationEvaluationCounts(
            total=totals[generation],
            by_algorithm=dict(by_algorithm[generation]),
        )
        for generation in sorted(totals)
    }


def read_generation_span(
    payload: Mapping[str, object], key: str
) -> tuple[int, int] | None:
    """Read a generation span stored under ``key`` by `build_cluster_digest`.

    Lists are accepted so that a digest reloaded from ``input.json`` can be re-rendered.

    Raises:
        ValueError: If ``key`` is missing or does not hold ``None`` or an ordered pair of
            generation numbers.
    """

    if key not in payload:
        raise ValueError(
            f"Evidence digest has no {key!r}; build it with build_cluster_digest()."
        )
    value = payload[key]
    if value is None:
        return None
    if (
        isinstance(value, tuple | list)
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        and value[0] <= value[1]
    ):
        return value[0], value[1]
    raise ValueError(
        f"Evidence digest {key!r} must be None or an ordered generation pair "
        f"(got {value!r})."
    )


def build_cluster_digest(
    *,
    evidence_window: tuple[PipelineEvidence, ...],
    clusters: tuple[ClusterDescriptor, ...],
    all_evidence: tuple[PipelineEvidence, ...] | None = None,
) -> dict[str, object]:
    """Build one digest entry per cluster from the recent evidence window.

    Presence is active presence: nested components whose gate was off are not counted
    as present in a pipeline. ``window_generations`` is the generation span of the
    window that the per-cluster evidence, trajectory, failure attribution and messages
    cover; the coverage and ``run_*`` keys cover every completed generation.
    """

    presence = active_algorithms_in_pipeline_evidence
    window_presence = [
        (evidence, frozenset(presence(evidence))) for evidence in evidence_window
    ]
    run_presence = (
        [(evidence, frozenset(presence(evidence))) for evidence in all_evidence]
        if all_evidence is not None
        else window_presence
    )
    digest_entries: list[dict[str, object]] = []
    for cluster in clusters:
        cluster_algorithm_ids = frozenset(cluster.algorithm_ids)
        relevant = [
            evidence
            for evidence, present in window_presence
            if not cluster_algorithm_ids.isdisjoint(present)
        ]
        relevant_run = [
            evidence
            for evidence, present in run_presence
            if not cluster_algorithm_ids.isdisjoint(present)
        ]
        successes = [e for e in relevant if e.is_success]
        failures = [e for e in relevant if e.is_failure]
        run_best = _best_fitness_with_generation(relevant_run)
        evaluated_algorithm_ids = sorted(
            algorithm_id
            for algorithm_id in cluster.algorithm_ids
            if any(algorithm_id in present for _, present in run_presence)
        )
        total_algorithms = len(cluster.algorithm_ids)
        coverage_evaluated = len(evaluated_algorithm_ids)
        coverage_untested = max(0, total_algorithms - coverage_evaluated)
        coverage_pct = (
            (coverage_evaluated / total_algorithms) * 100.0
            if total_algorithms > 0
            else 0.0
        )
        digest_entries.append(
            {
                "cluster_id": cluster.cluster_id,
                "evaluations": len(relevant),
                "successes": len(successes),
                "failures": len(failures),
                "best_fitness": _best_fitness(relevant),
                "mean_fitness": _mean_fitness(relevant),
                "failure_mode_counts": dict(Counter(e.status for e in failures)),
                "failure_attribution": _failure_attribution(
                    failures, owners=frozenset(cluster.algorithm_ids)
                ),
                "top_failure_messages": _top_failure_messages(failures),
                "recent_budget_share": _budget_share(
                    evidence_window=evidence_window,
                    relevant=relevant,
                ),
                "algorithm_coverage_evaluated": coverage_evaluated,
                "algorithm_coverage_total": total_algorithms,
                "algorithm_coverage_pct": coverage_pct,
                "algorithm_coverage_untested": coverage_untested,
                "run_evaluations": len(relevant_run),
                "run_successes": sum(1 for e in relevant_run if e.is_success),
                "run_failures": sum(1 for e in relevant_run if e.is_failure),
                "run_best_fitness": run_best[0] if run_best is not None else None,
                "run_best_generation": run_best[1] if run_best is not None else None,
                **_trajectory_payload(relevant),
            }
        )
    return {
        "window_generations": generation_span(evidence_window),
        "clusters": digest_entries,
    }


def build_algorithm_summaries(
    *,
    evidence_window: tuple[PipelineEvidence, ...],
    cluster: ClusterDescriptor,
    all_evidence: tuple[PipelineEvidence, ...] | None = None,
    exclude_inactive_nested: bool = False,
    attribute_failures: bool = False,
) -> tuple[dict[str, object], ...]:
    """Build cluster-local algorithm summaries from the recent evidence window.

    With ``exclude_inactive_nested``, nested components whose gate was off are not
    credited with the pipelines that recorded them; hierarchical callers always pass it,
    so that the summaries agree with `count_evaluations_by_generation` (Stage 2 checks
    that they do). With ``attribute_failures``, each summary carries a
    ``failure_attribution`` and each outcome trace the step that raised it
    (``raising``).
    """

    run_evidence = all_evidence if all_evidence is not None else evidence_window
    presence = _presence(exclude_inactive_nested)
    summaries: list[dict[str, object]] = []
    for algorithm_id in cluster.algorithm_ids:
        relevant_recent = [
            evidence
            for evidence in evidence_window
            if algorithm_id in presence(evidence)
        ]
        relevant_run = [
            evidence for evidence in run_evidence if algorithm_id in presence(evidence)
        ]
        attribution = (
            {
                "failure_attribution": _failure_attribution(
                    [evidence for evidence in relevant_run if evidence.is_failure],
                    owners=frozenset({algorithm_id}),
                )
            }
            if attribute_failures
            else {}
        )
        summaries.append(
            {
                "algorithm_id": algorithm_id,
                "evaluations": len(relevant_run),
                "successes": sum(1 for evidence in relevant_run if evidence.is_success),
                "failures": sum(1 for evidence in relevant_run if evidence.is_failure),
                "best_fitness": _best_fitness(relevant_run),
                "mean_fitness": _mean_fitness(relevant_run),
                "last_evaluated_generation": max(
                    (evidence.generation for evidence in relevant_run), default=None
                ),
                "failure_mode_counts": dict(
                    Counter(
                        evidence.status
                        for evidence in relevant_run
                        if evidence.is_failure
                    )
                ),
                **attribution,
                **_trajectory_payload(relevant_recent),
                "outcome_traces": tuple(
                    _outcome_trace(evidence, attribute_failures=attribute_failures)
                    for evidence in _representative_algorithm_traces(relevant_run)
                ),
            }
        )
    return tuple(summaries)


def render_algorithm_coverage_text(
    *,
    summaries_by_cluster: dict[str, tuple[dict[str, object], ...]],
    focused_cluster_ids: tuple[str, ...],
) -> str:
    """Render run-global algorithm coverage for the focused clusters."""

    lines = ["Algorithm coverage in focused clusters (all gens):"]
    for cluster_id in focused_cluster_ids:
        summaries = summaries_by_cluster.get(cluster_id, ())
        if len(summaries) == 0:
            continue
        evaluated = sorted(
            str(summary.get("algorithm_id"))
            for summary in summaries
            if isinstance(summary, dict) and int(summary.get("evaluations", 0)) > 0
        )
        all_algorithms = sorted(
            str(summary.get("algorithm_id"))
            for summary in summaries
            if isinstance(summary, dict)
            and isinstance(summary.get("algorithm_id"), str)
        )
        untested = [
            algorithm for algorithm in all_algorithms if algorithm not in evaluated
        ]
        total = len(all_algorithms)
        pct = (len(evaluated) / total * 100.0) if total > 0 else 0.0
        lines.append(f"{cluster_id}:")
        evaluated_names = ", ".join(evaluated) if evaluated else "none"
        lines.append(
            f"  Evaluated: {len(evaluated)} of {total} ({pct:.0f}%) — {evaluated_names}"
        )
        if untested:
            lines.append(f"  Untested ({len(untested)}): {', '.join(untested)}")
        else:
            lines.append("  Untested (0): none")
    return "\n".join(lines)


def build_parameter_evidence_projection(
    *,
    evidence_window: tuple[PipelineEvidence, ...],
    surface: ActionSurfaceIndex,
    eligible_algorithm_ids: tuple[str, ...],
    exclude_inactive_nested: bool = False,
    attribute_failures: bool = False,
    all_evidence: tuple[PipelineEvidence, ...] | None = None,
) -> dict[str, object]:
    """Build Stage-3 evidence items and per-handle summaries from sampler traces.

    With ``exclude_inactive_nested``, draws of gated-off nested components and of the
    selectors that chose them are skipped, and such components are not credited with the
    pipelines that recorded them. With ``attribute_failures``, each per-algorithm outcome
    trace carries the step that raised it (``raising``). With ``all_evidence`` (every
    completed generation), an algorithm without window evaluations takes representative
    outcome traces from all gens instead, and each per-algorithm projection records
    where its traces come from (``trace_scope``: ``"window"`` or ``"all_gens"``).
    """

    eligible = set(eligible_algorithm_ids)
    presence = _presence(exclude_inactive_nested)
    target_lookup = {target.target: target for target in surface.targets}
    # Traced categorical values are positions in a dense option catalog; sparse
    # (algorithm-global) catalogs cannot be indexed by them.
    catalog_labels_by_target = {
        target.target: option_label_by_idx(target.option_catalog)
        for target in surface.targets
        if isinstance(target, CategoricalTarget)
        and not uses_sparse_option_indices(target)
    }
    unmapped_categorical_values: set[tuple[str, str]] = set()
    items: list[dict[str, object]] = []
    categorical: dict[str, Counter[str]] = defaultdict(Counter)
    numeric: dict[str, list[float]] = defaultdict(list)
    boolean: dict[str, Counter[str]] = defaultdict(Counter)
    counts: Counter[str] = Counter()
    items_by_algorithm: dict[str, list[dict[str, object]]] = defaultdict(list)

    for evidence in evidence_window:
        activity = (
            nested_activity(evidence.pipeline_json)
            if exclude_inactive_nested
            else NO_NESTED_ACTIVITY
        )
        for event in _trace_events(evidence):
            handle = event["handle"]
            target = target_lookup.get(handle)
            if target is None:
                continue
            owner = _owner_algorithm(handle)
            if owner not in eligible:
                continue
            if (
                owner in activity.inactive_component_ids
                or handle in activity.inactive_selector_handles
            ):
                continue
            counts[handle] += 1
            value = event["value"]
            label = event.get("label")
            if isinstance(target, CategoricalTarget):
                catalog_label = _catalog_label(
                    catalog_labels_by_target.get(handle), value
                )
                if catalog_label is None:
                    unmapped_categorical_values.add((handle, repr(value)))
                else:
                    label = catalog_label
            items.append(
                {
                    "evaluation_id": evidence.evaluation_id,
                    "generation": evidence.generation,
                    "status": evidence.status,
                    "fitness": list(evidence.fitness or ()),
                    "owner_algorithm": owner,
                    "pipeline_repr": evidence.pipeline_repr,
                    "target": handle,
                    "target_kind": target.kind,
                    "value": value,
                    "label": label,
                }
            )
            item = items[-1]
            items_by_algorithm[owner].append(item)
            if isinstance(target, BooleanTarget):
                boolean[handle][str(value).lower()] += 1
            elif isinstance(target, NumericTarget):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric[handle].append(float(value))
            elif isinstance(target, CategoricalTarget):
                categorical[handle][str(label or value)] += 1

    if unmapped_categorical_values:
        logger.warning(
            "Categorical trace values are not in the action-surface option catalog; "
            "using the trace labels instead (target, value): %s",
            sorted(unmapped_categorical_values),
        )
    return {
        "items": tuple(items),
        "target_counts": dict(counts),
        "categorical": {
            target: {
                "observed_labels": dict(counter),
            }
            for target, counter in sorted(categorical.items())
        },
        "numeric": {
            target: {
                "count": len(values),
                "mean": sum(values) / len(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
            for target, values in sorted(numeric.items())
        },
        "boolean": {
            target: {
                "observed_values": dict(counter),
            }
            for target, counter in sorted(boolean.items())
        },
        "by_algorithm": {
            algorithm_id: _algorithm_parameter_projection(
                algorithm_id=algorithm_id,
                relevant_evidence=[
                    evidence
                    for evidence in evidence_window
                    if algorithm_id in presence(evidence)
                ],
                items=tuple(items_by_algorithm.get(algorithm_id, ())),
                attribute_failures=attribute_failures,
                run_evidence=(
                    None
                    if all_evidence is None
                    else [
                        evidence
                        for evidence in all_evidence
                        if algorithm_id in presence(evidence)
                    ]
                ),
            )
            for algorithm_id in eligible_algorithm_ids
        },
    }


def render_cluster_trajectory_digest_text(
    *,
    cluster_digest: dict[str, object],
    focused_cluster_ids: tuple[str, ...],
) -> str:
    """Render the focused clusters' recent-window trajectories for the memory stage.

    Raises:
        ValueError: If the digest was not built by `build_cluster_digest`.
    """

    window = read_generation_span(cluster_digest, "window_generations")
    if window is None:
        return _NO_COMPLETED_GENERATIONS_TEXT
    clusters = cluster_digest.get("clusters")
    entries = clusters if isinstance(clusters, list) else []
    by_cluster = {
        entry["cluster_id"]: entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("cluster_id"), str)
    }
    lines: list[str] = []
    for cluster_id in focused_cluster_ids:
        payload = by_cluster.get(cluster_id)
        if not isinstance(payload, dict):
            continue
        lines.append(
            _render_trajectory_digest_line(label=cluster_id, payload=payload)
            or f"{cluster_id}: {_NO_WINDOW_EVALUATIONS_TEXT}"
        )
    if not lines:
        return "No focused-cluster trajectory digest available."
    return "\n".join((f"Recent window ({format_generation_range(window)}):", *lines))


def render_algorithm_trajectory_digest_text(
    *,
    summaries_by_cluster: dict[str, tuple[dict[str, object], ...]],
    focused_cluster_ids: tuple[str, ...],
    window_generations: tuple[int, int] | None,
) -> str:
    """Render the focused algorithms' recent-window trajectories for the memory stage.

    ``window_generations`` is the generation span of the evidence window the summaries'
    trajectories were built from. Algorithms without evaluations in it are not listed.
    """

    if window_generations is None:
        return _NO_COMPLETED_GENERATIONS_TEXT
    lines: list[str] = []
    for cluster_id in focused_cluster_ids:
        summaries = summaries_by_cluster.get(cluster_id, ())
        if not summaries:
            continue
        algorithm_lines: list[str] = []
        for payload in summaries:
            if not isinstance(payload, dict):
                continue
            algorithm_id = payload.get("algorithm_id")
            if not isinstance(algorithm_id, str):
                continue
            line = _render_trajectory_digest_line(label=algorithm_id, payload=payload)
            if line is not None:
                algorithm_lines.append(f"  {line}")
        lines.append(f"Cluster {cluster_id}:")
        lines.extend(algorithm_lines or [f"  {_NO_WINDOW_EVALUATIONS_TEXT}"])
    if not lines:
        return "No focused-algorithm trajectory digest available."
    return "\n".join(
        (
            f"Recent window ({format_generation_range(window_generations)}); "
            "algorithms without evaluations in this window are not listed:",
            *lines,
        )
    )


def _presence(
    exclude_inactive_nested: bool,
) -> Callable[[PipelineEvidence], tuple[str, ...]]:
    return (
        active_algorithms_in_pipeline_evidence
        if exclude_inactive_nested
        else algorithms_in_pipeline_evidence
    )


def _outcome_trace(
    evidence: PipelineEvidence, *, attribute_failures: bool
) -> dict[str, object]:
    trace: dict[str, object] = {
        "generation": evidence.generation,
        "status": evidence.status,
        "fitness": list(evidence.fitness or ()),
        "pipeline_repr": evidence.pipeline_repr,
        "pipeline_json": evidence.pipeline_json,
        "error_type": evidence.error_type,
        "error_message": evidence.error_message,
    }
    if attribute_failures:
        trace["raising"] = (
            _raising_payload(raising_attribution(evidence))
            if evidence.is_failure
            else None
        )
    return trace


def _raising_payload(attribution: RaisingAttribution) -> dict[str, object]:
    """Encode a raising attribution as JSON-native data for prompt rendering."""

    if isinstance(attribution, str):
        return {"status": attribution}
    return {
        "status": "raised",
        "index": attribution.index,
        "step": attribution.step,
        "algorithm": attribution.algorithm,
    }


def _active_host_step_indices(
    evidence: PipelineEvidence, *, owners: frozenset[str]
) -> frozenset[int]:
    """Return the top-level steps that host an active nested component in ``owners``."""

    return frozenset(
        placement.host_step_index
        for placement in nested_component_placements(evidence.pipeline_json)
        if placement.active and placement.component_id in owners
    )


def _failure_attribution(
    failures: Sequence[PipelineEvidence], *, owners: frozenset[str]
) -> dict[str, object]:
    """Count failures by whether one of ``owners`` raised them.

    A failure is ``own`` when an owner raised it, or when it was raised inside a
    top-level step that is an owner. It is ``host``
    when it was raised inside the host step of an active nested owner by another
    algorithm: the host itself, a sibling component, or a limit that stopped the worker
    while the host step ran (only the step is known then). Every other attributed
    failure is ``other``. ``own``, ``host`` and ``other`` list ``{status, algorithm,
    count}`` entries; ``unknown`` and ``not_recorded`` count failures by status whose
    raising step is unknown or predates the record.
    """

    own: Counter[tuple[str, str]] = Counter()
    host: Counter[tuple[str, str]] = Counter()
    other: Counter[tuple[str, str]] = Counter()
    unknown: Counter[str] = Counter()
    not_recorded: Counter[str] = Counter()
    for evidence in failures:
        attribution = raising_attribution(evidence)
        if isinstance(attribution, str):
            unrecorded = unknown if attribution == "unknown" else not_recorded
            unrecorded[evidence.status] += 1
        elif attribution.algorithm in owners or attribution.step in owners:
            own[(evidence.status, attribution.algorithm)] += 1
        elif attribution.index in _active_host_step_indices(evidence, owners=owners):
            host[(evidence.status, attribution.algorithm)] += 1
        else:
            other[(evidence.status, attribution.algorithm)] += 1
    return {
        "own": _status_algorithm_entries(own),
        "host": _status_algorithm_entries(host),
        "other": _status_algorithm_entries(other),
        "unknown": dict(sorted(unknown.items())),
        "not_recorded": dict(sorted(not_recorded.items())),
    }


def _status_algorithm_entries(
    counts: Counter[tuple[str, str]],
) -> list[dict[str, object]]:
    return [
        {"status": status, "algorithm": algorithm, "count": count}
        for (status, algorithm), count in sorted(
            counts.items(), key=lambda item: (-item[1], *item[0])
        )
    ]


def _top_failure_messages(
    failures: Sequence[PipelineEvidence],
    *,
    limit: int = _TOP_FAILURE_MESSAGE_LIMIT,
) -> tuple[dict[str, object], ...]:
    """Group failures by status, raising step and message, most frequent first.

    Messages are grouped with their numbers masked, so the same error raised with
    different sizes or counts forms one group; each group shows its latest message.
    """

    groups: dict[
        tuple[str, str | tuple[str, str], str],
        list[tuple[PipelineEvidence, RaisingAttribution]],
    ] = defaultdict(list)
    for evidence in failures:
        attribution = raising_attribution(evidence)
        raised_by = (
            attribution
            if isinstance(attribution, str)
            else (attribution.step, attribution.algorithm)
        )
        message = " ".join((evidence.error_message or "").split())
        key = (evidence.status, raised_by, _FAILURE_MESSAGE_NUMBER_RE.sub("#", message))
        groups[key].append((evidence, attribution))

    entries: list[tuple[tuple[int, int, str, str, str], dict[str, object]]] = []
    for (status, raised_by, normalized), members in groups.items():
        latest, attribution = max(members, key=lambda member: _recency(member[0]))
        entries.append(
            (
                (-len(members), -latest.generation, status, normalized, str(raised_by)),
                {
                    "status": status,
                    "count": len(members),
                    "raising": _raising_payload(attribution),
                    "message": latest.error_message,
                },
            )
        )
    return tuple(
        entry for _, entry in sorted(entries, key=lambda item: item[0])[:limit]
    )


def _recency(evidence: PipelineEvidence) -> tuple[int, int]:
    sequence = evidence.evaluation_seq
    return evidence.generation, -1 if sequence is None else sequence


def _algorithm_names_from_pipeline_json(
    pipeline_json: object,
    *,
    registry_names: set[str],
) -> tuple[str, ...]:
    if not isinstance(pipeline_json, Mapping):
        return ()
    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, list):
        return ()

    names: list[str] = []
    for item in algorithms:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        if isinstance(name, str) and name:
            names.append(name)
        names.extend(
            _nested_algorithm_names_from_params(
                item.get("params"),
                registry_names=registry_names,
            )
        )
    return tuple(names)


def _nested_algorithm_names_from_params(
    params: object,
    *,
    registry_names: set[str],
) -> tuple[str, ...]:
    if not isinstance(params, Mapping):
        return ()

    names: list[str] = []
    _collect_nested_algorithm_names(
        value=params,
        registry_names=registry_names,
        depth=0,
        names=names,
    )
    return tuple(names)


def _collect_nested_algorithm_names(
    *,
    value: object,
    registry_names: set[str],
    depth: int,
    names: list[str],
) -> None:
    if depth > _NESTED_ALGORITHM_SCAN_DEPTH:
        return
    if isinstance(value, Mapping):
        name = _algorithm_name_from_payload(value.get("algorithm"))
        if name in registry_names:
            names.append(name)
        if depth >= _NESTED_ALGORITHM_SCAN_DEPTH:
            return
        for child in value.values():
            if isinstance(child, Mapping):
                _collect_nested_algorithm_names(
                    value=child,
                    registry_names=registry_names,
                    depth=depth + 1,
                    names=names,
                )
            elif isinstance(child, list):
                _collect_nested_algorithm_names(
                    value=child,
                    registry_names=registry_names,
                    depth=depth + 1,
                    names=names,
                )
    elif isinstance(value, list):
        if depth >= _NESTED_ALGORITHM_SCAN_DEPTH:
            return
        for child in value:
            _collect_nested_algorithm_names(
                value=child,
                registry_names=registry_names,
                depth=depth + 1,
                names=names,
            )


def _algorithm_name_from_payload(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return stripped.rsplit(".", maxsplit=1)[-1]


def _algorithm_name_from_trace_label(
    label: object,
    *,
    registry_names: set[str],
) -> str | None:
    if not isinstance(label, str):
        return None
    if label in registry_names:
        return label
    match = _SYMBOL_TRACE_LABEL_RE.fullmatch(label)
    if match is None:
        return None
    name = match.group("name")
    return name if name in registry_names else None


def _budget_share(
    *,
    evidence_window: tuple[PipelineEvidence, ...],
    relevant: list[PipelineEvidence],
) -> float:
    if len(evidence_window) == 0:
        return 0.0
    return len(relevant) / max(len(evidence_window), 1)


def _best_fitness(items: list[PipelineEvidence]) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in items
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    return max(values) if values else None


def _best_fitness_with_generation(
    items: list[PipelineEvidence],
) -> tuple[float, int] | None:
    """Return the best primary fitness and the earliest generation that reached it."""

    scored = [
        (float(evidence.fitness[0]), evidence.generation)
        for evidence in items
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    if not scored:
        return None
    best = max(fitness for fitness, _ in scored)
    return best, min(generation for fitness, generation in scored if fitness == best)


def _mean_fitness(items: list[PipelineEvidence]) -> float | None:
    values = [
        float(evidence.fitness[0])
        for evidence in items
        if evidence.fitness is not None and len(evidence.fitness) > 0
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _representative_algorithm_traces(
    items: list[PipelineEvidence],
    *,
    max_successes: int = 3,
    max_failures: int = 2,
) -> tuple[PipelineEvidence, ...]:
    successes = sorted(
        (item for item in items if item.is_success),
        key=lambda item: (
            (
                -float(item.fitness[0])
                if item.fitness is not None and len(item.fitness) > 0
                else float("inf")
            ),
            -item.generation,
            item.pipeline_repr,
        ),
    )[:max_successes]
    failures = sorted(
        (item for item in items if item.is_failure),
        key=lambda item: (-item.generation, item.status, item.pipeline_repr),
    )[:max_failures]
    return _ordered_algorithm_traces([*successes, *failures])


def _ordered_algorithm_traces(
    items: list[PipelineEvidence] | tuple[PipelineEvidence, ...],
) -> tuple[PipelineEvidence, ...]:
    return tuple(
        sorted(
            items,
            key=lambda item: (
                -item.generation,
                0 if item.is_success else 1,
                (
                    -float(item.fitness[0])
                    if item.fitness is not None and len(item.fitness) > 0
                    else float("inf")
                ),
                item.status,
                item.pipeline_repr,
            ),
        )
    )


def _trace_events(evidence: PipelineEvidence) -> tuple[dict[str, object], ...]:
    prefixes = sorted(
        {key.split(".", 1)[0] for key in evidence.sampler_trace if ".handle" in key}
    )
    items: list[dict[str, object]] = []
    for prefix in prefixes:
        handle = evidence.sampler_trace.get(f"{prefix}.handle")
        value = evidence.sampler_trace.get(f"{prefix}.value")
        label = evidence.sampler_trace.get(f"{prefix}.label")
        if not isinstance(handle, str):
            continue
        items.append(
            {
                "handle": handle,
                "value": value,
                "label": label if isinstance(label, str) else None,
            }
        )
    return tuple(items)


def _catalog_label(
    labels_by_idx: Mapping[int, str | None] | None, value: object
) -> str | None:
    """Label a sampled categorical option with the action surface's own catalog label.

    Sampler traces label primitives with ``repr`` (``"'lsqr'"``) while the catalog, and
    therefore the legal ``option_label`` vocabulary, uses ``str`` (``"lsqr"``). The traced
    value is the option index, so the catalog label is recovered from it. Returns
    ``None`` when the value does not index a labelled catalog option.
    """

    if labels_by_idx is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)) or not float(value).is_integer():
        return None
    return labels_by_idx.get(int(value))


def _owner_algorithm(handle: str) -> str | None:
    if "_" not in handle:
        return None
    return handle.split("_", 1)[0]


def format_trajectory_bin(payload: Mapping[str, object]) -> str:
    """Render one generation bin: ``gen 3: evals=2, success=1.00, mean=0.650, best=0.700``."""

    return (
        f"gen {payload.get('generation')}: evals={payload.get('evaluations')}, "
        f"success={_format_digest_number(payload.get('success_rate'), precision=2)}, "
        f"mean={_format_digest_number(payload.get('mean_fitness'))}, "
        f"best={_format_digest_number(payload.get('best_fitness'))}"
    )


def _render_trajectory_digest_line(
    *,
    label: str,
    payload: dict[str, object],
) -> str | None:
    """Render one digest line with every window bin, or ``None`` without bins.

    The change fragment compares the first and last bins (the bins the payload's
    deltas were computed from), so it is rendered only with at least two bins and
    names both generations.
    """

    trajectory_payload = payload.get("trajectory")
    trajectory = [
        item
        for item in (
            trajectory_payload if isinstance(trajectory_payload, tuple | list) else ()
        )
        if isinstance(item, dict)
    ]
    if not trajectory:
        return None
    line = f"{label}: " + "; ".join(format_trajectory_bin(item) for item in trajectory)
    if len(trajectory) < 2:
        return line
    return (
        f"{line} | change (gen {trajectory[0].get('generation')} → "
        f"gen {trajectory[-1].get('generation')}): "
        f"mean={format_signed_change(payload.get('delta_mean_fitness'))}, "
        f"best={format_signed_change(payload.get('delta_best_fitness'))}, "
        "success rate="
        f"{format_signed_change(payload.get('delta_success_rate'), precision=2)}"
    )


def _trajectory_payload(items: list[PipelineEvidence]) -> dict[str, object]:
    trajectory = _generation_bins(items)
    return {
        "trajectory": trajectory,
        **_trajectory_deltas(trajectory),
    }


def _generation_bins(items: list[PipelineEvidence]) -> tuple[dict[str, object], ...]:
    by_generation: dict[int, list[PipelineEvidence]] = defaultdict(list)
    for item in items:
        by_generation[item.generation].append(item)
    bins: list[dict[str, object]] = []
    for generation in sorted(by_generation):
        generation_items = by_generation[generation]
        successes = [item for item in generation_items if item.is_success]
        failures = [item for item in generation_items if item.is_failure]
        evaluations = len(generation_items)
        bins.append(
            {
                "generation": generation,
                "evaluations": evaluations,
                "successes": len(successes),
                "failures": len(failures),
                "success_rate": (
                    len(successes) / evaluations if evaluations > 0 else None
                ),
                "mean_fitness": _mean_fitness(generation_items),
                "best_fitness": _best_fitness(generation_items),
            }
        )
    return tuple(bins)


def _trajectory_deltas(
    trajectory: tuple[dict[str, object], ...],
) -> dict[str, float | None]:
    if len(trajectory) < 2:
        return {
            "delta_mean_fitness": None,
            "delta_best_fitness": None,
            "delta_success_rate": None,
        }
    first = trajectory[0]
    last = trajectory[-1]
    return {
        "delta_mean_fitness": _subtract_metric(
            last.get("mean_fitness"), first.get("mean_fitness")
        ),
        "delta_best_fitness": _subtract_metric(
            last.get("best_fitness"), first.get("best_fitness")
        ),
        "delta_success_rate": _subtract_metric(
            last.get("success_rate"), first.get("success_rate")
        ),
    }


def _subtract_metric(current: object, previous: object) -> float | None:
    if not isinstance(current, (int, float)) or not isinstance(previous, (int, float)):
        return None
    return float(current) - float(previous)


def _algorithm_parameter_projection(
    *,
    algorithm_id: str,
    relevant_evidence: list[PipelineEvidence],
    items: tuple[dict[str, object], ...],
    attribute_failures: bool,
    run_evidence: list[PipelineEvidence] | None,
) -> dict[str, object]:
    categorical: dict[str, Counter[str]] = defaultdict(Counter)
    categorical_fitness: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    numeric: dict[str, list[float]] = defaultdict(list)
    numeric_successes: dict[str, list[tuple[float, float]]] = defaultdict(list)
    numeric_failures: dict[str, list[float]] = defaultdict(list)
    boolean: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        target = item.get("target")
        if not isinstance(target, str):
            continue
        target_kind = item.get("target_kind")
        label = item.get("label")
        value = item.get("value")
        if target_kind == "boolean":
            boolean[target][str(value).lower()] += 1
        elif target_kind == "numeric":
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[target].append(float(value))
                fitness = _primary_fitness(item)
                if fitness is not None:
                    numeric_successes[target].append((float(value), fitness))
                elif item.get("status") != "SUCCESS":
                    numeric_failures[target].append(float(value))
        elif target_kind == "categorical":
            label_key = str(label or value)
            categorical[target][label_key] += 1
            fitness = _primary_fitness(item)
            if fitness is not None:
                categorical_fitness[target][label_key].append(fitness)

    fitness_by_label_by_target = {
        t: {lbl: sum(fits) / len(fits) for lbl, fits in label_fits.items() if fits}
        for t, label_fits in categorical_fitness.items()
    }
    success_count_by_label_by_target = {
        t: {lbl: len(fits) for lbl, fits in label_fits.items() if fits}
        for t, label_fits in categorical_fitness.items()
    }

    return {
        "algorithm_id": algorithm_id,
        "items": items,
        "categorical": {
            target: {"observed_labels": dict(counter)}
            for target, counter in sorted(categorical.items())
        },
        "numeric": {
            target: {
                "count": len(values),
                "mean": sum(values) / len(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
            for target, values in sorted(numeric.items())
        },
        "numeric_outcomes": {
            target: _numeric_outcome_summary(
                numeric_successes.get(target, []), numeric_failures.get(target, [])
            )
            for target in sorted(numeric)
        },
        "boolean": {
            target: {"observed_values": dict(counter)}
            for target, counter in sorted(boolean.items())
        },
        "categorical_fitness": fitness_by_label_by_target,
        "categorical_fitness_counts": success_count_by_label_by_target,
        **_trajectory_payload(relevant_evidence),
        "failure_mode_counts": dict(
            Counter(
                evidence.status for evidence in relevant_evidence if evidence.is_failure
            )
        ),
        **_parameter_outcome_traces(
            relevant_evidence,
            run_evidence=run_evidence,
            attribute_failures=attribute_failures,
        ),
    }


def _primary_fitness(item: Mapping[str, object]) -> float | None:
    """Return the primary objective of a successful parameter event, else None."""

    if item.get("status") != "SUCCESS":
        return None
    fitness_list = item.get("fitness")
    if not isinstance(fitness_list, list) or not fitness_list:
        return None
    first_fitness = fitness_list[0]
    if isinstance(first_fitness, bool) or not isinstance(first_fitness, (int, float)):
        return None
    return float(first_fitness)


def _numeric_outcome_summary(
    successes: list[tuple[float, float]], failures: list[float]
) -> dict[str, object]:
    """Summarize the values drawn by successful and by failed evaluations of one target."""

    best_value, best_fitness = (
        max(successes, key=lambda pair: pair[1]) if successes else (None, None)
    )
    success_values = [value for value, _ in successes]
    return {
        "success_count": len(successes),
        "success_min": min(success_values) if success_values else None,
        "success_max": max(success_values) if success_values else None,
        "best_fitness": best_fitness,
        "best_value": best_value,
        "failure_count": len(failures),
        "failure_min": min(failures) if failures else None,
        "failure_max": max(failures) if failures else None,
    }


def _parameter_outcome_traces(
    relevant_evidence: list[PipelineEvidence],
    *,
    run_evidence: list[PipelineEvidence] | None,
    attribute_failures: bool,
) -> dict[str, object]:
    """Return an algorithm's Stage-3 outcome traces and, with ``run_evidence``, their scope.

    Every window evaluation is a trace. An algorithm without window evaluations falls
    back to representative evaluations of all gens, as its Stage-2 card shows them.
    """

    if not relevant_evidence and run_evidence:
        evidence, scope = _representative_algorithm_traces(run_evidence), "all_gens"
    else:
        evidence, scope = _ordered_algorithm_traces(relevant_evidence), "window"
    traces = tuple(
        _outcome_trace(item, attribute_failures=attribute_failures) for item in evidence
    )
    if run_evidence is None:
        return {"outcome_traces": traces}
    return {"outcome_traces": traces, "trace_scope": scope}


def _format_digest_number(value: object, *, precision: int = 3) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{float(value):.{precision}f}"
