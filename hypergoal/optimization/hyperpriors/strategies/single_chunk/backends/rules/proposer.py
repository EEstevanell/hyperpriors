"""Stateless L1-L4 proposer for the ``rules`` / ``rules_online`` backends.

Layers: L1 static component table (experiment-supplied), L2
online component counters, L3 online parameter-option counters, and L4 the
generic message parser — all emitting only the marginal action channel
(``AvoidCategorical``, ``SetBooleanPrior``, ``ClampNumeric``), never
``PreferCategorical``. Composition collapses duplicate identities to the
strongest tier and abstains on conflicting directions; budgeting reserves
static -> online-components -> online-options -> parser slots and fails
explicitly when ``budgets.max_actions`` cannot hold the defining layers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    Action,
    ActionSurfaceIndex,
    ActionTarget,
    AvoidCategorical,
    BooleanTarget,
    CategoricalTarget,
    ClampNumeric,
    SetBooleanPrior,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.rules.parser import (
    parse_and_compile_message,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.rules.table import (
    ONLINE_COMPONENT_MINIMUM_FAILURES,
    ONLINE_COMPONENT_TOP_N,
    ONLINE_OPTION_MINIMUM_FAILURES,
    ONLINE_OPTION_TOP_N,
    STATIC_TOP_N,
    RulesTable,
    SemanticStrengthName,
    boolean_prior_for_strength,
    odds_matched_strength,
)

# ---------------------------------------------------------------------------
# Proposer: layers L1-L4 over the marginal action channel.
# ---------------------------------------------------------------------------

ALGORITHM_GLOBAL_TARGET = "__ALGORITHM_GLOBAL__"

_ENVELOPE_SCHEMA_VERSION = "hyperpriors.action_envelope.tier1"
_RULES_SUMMARY_SCHEMA_VERSION = "hyperpriors.rules_summary.v1"
_STRUCT_HANDLE_PREFIX = "STRUCT.NEXT|"

_LAYER_STATIC = "static"
_LAYER_ONLINE_COMPONENTS = "online_components"
_LAYER_ONLINE_OPTIONS = "online_options"
_LAYER_PARSER = "parser"
_LAYER_PRIORITY: dict[str, int] = {
    _LAYER_STATIC: 0,
    _LAYER_ONLINE_COMPONENTS: 1,
    _LAYER_ONLINE_OPTIONS: 2,
    _LAYER_PARSER: 3,
}
_STRENGTH_PRIORITY: dict[SemanticStrengthName, int] = {
    "weak": 0,
    "moderate": 1,
    "strong": 2,
}


class RulesProposalError(ValueError):
    """Raised when the rules backend cannot construct a valid proposal."""


@dataclass(frozen=True, slots=True)
class RulesProposalResult:
    """A deterministic envelope payload plus its reconciled summary."""

    envelope_payload: dict[str, object]
    summary_payload: dict[str, object]


@dataclass(frozen=True, slots=True)
class _RateSelection:
    """One rate-ranked selection shared by the L2 and L3 layers."""

    key: tuple[str, ...] | tuple[str, int, str]
    failure_count: int
    success_count: int
    failure_rate: float
    rank: int
    strength: SemanticStrengthName


@dataclass(frozen=True, slots=True)
class _Candidate:
    """One pre-composition action candidate with its layer provenance."""

    action: Action
    layer: str
    rank: int
    evaluation_id: str | None
    pattern_id: str | None
    decision_id: str | None


@dataclass(frozen=True, slots=True)
class _ComposedAction:
    """One post-composition action with merged provenance."""

    action: Action
    layer: str
    rank: int
    support_ids: tuple[str, ...]
    min_pattern_id: str
    decision_ids: tuple[str, ...]


def _top_level_component_names(pipeline_json: Mapping[str, object]) -> set[str]:
    """Return the unique top-level algorithm names of one evaluation."""

    names: set[str] = set()
    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, Sequence) or isinstance(algorithms, (str, bytes)):
        return names
    for entry in algorithms:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        if isinstance(name, str) and name:
            names.add(name.split(".")[-1])
    return names


def _evaluation_option_keys(
    trace: Mapping[str, str | int | float | bool],
) -> set[tuple[str, int, str]]:
    """Return unique ``(handle, option_key, kind)`` trace decisions.

    Only ``categorical`` and ``boolean`` decisions participate;
    ``STRUCT.NEXT|*`` handles and every other sampling method are structure
    or numeric decisions owned by other layers.
    """

    keys: set[tuple[str, int, str]] = set()
    idx = 0
    while True:
        prefix = f"{idx:04d}"
        method = trace.get(f"{prefix}.method")
        if method is None:
            return keys
        handle = trace.get(f"{prefix}.handle")
        value = trace.get(f"{prefix}.value")
        idx += 1
        if not isinstance(method, str) or not isinstance(handle, str):
            continue
        if handle.startswith(_STRUCT_HANDLE_PREFIX):
            continue
        if method == "categorical":
            if isinstance(value, int) and not isinstance(value, bool):
                keys.add((handle, value, "categorical"))
        elif method == "boolean":
            if isinstance(value, bool):
                keys.add((handle, int(value), "boolean"))


def _rate_ranked_selections(
    exposures: dict[tuple[str, ...] | tuple[str, int, str], list[int]],
    *,
    minimum_failures: int,
    top_n: int,
) -> tuple[list[_RateSelection], list[_RateSelection]]:
    """Rank exposure counters by ``(-rate, -f, key)`` under the shared rule.

    Returns ``(selected, eligible)``: the top-``top_n`` selections and the
    full ranked list of every counter meeting ``minimum_failures``, so the
    summary can audit what was eligible but not selected.
    """

    eligible_counts = [
        (key, counts[0], counts[1])
        for key, counts in exposures.items()
        if counts[0] >= minimum_failures
    ]
    eligible_counts.sort(
        key=lambda item: (
            -(item[1] / (item[1] + item[2])),
            -item[1],
            item[0],
        )
    )
    eligible: list[_RateSelection] = []
    for rank, (key, failure_count, success_count) in enumerate(
        eligible_counts, start=1
    ):
        eligible.append(
            _RateSelection(
                key=key,
                failure_count=failure_count,
                success_count=success_count,
                failure_rate=failure_count / (failure_count + success_count),
                rank=rank,
                strength=odds_matched_strength(failure_count, success_count),
            )
        )
    return eligible[:top_n], eligible


def _action_identity(action: Action) -> tuple[object, ...]:
    if isinstance(action, AvoidCategorical):
        return ("categorical", action.chunk_id, action.target, action.option_idx)
    if isinstance(action, SetBooleanPrior):
        return ("boolean", action.chunk_id, action.target)
    if isinstance(action, ClampNumeric):
        return ("numeric", action.chunk_id, action.target)
    raise RulesProposalError(
        f"The rules backend never emits {type(action).__name__} actions."
    )


def _identity_str(identity: tuple[object, ...]) -> str:
    return "|".join(str(part) for part in identity)


def _action_payload(action: Action) -> dict[str, object]:
    if isinstance(action, AvoidCategorical):
        return {
            "type": "AvoidCategorical",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "option_idx": action.option_idx,
            "strength": action.strength,
            "confidence": action.confidence,
            "rationale": action.rationale,
        }
    if isinstance(action, SetBooleanPrior):
        return {
            "type": "SetBooleanPrior",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "p_true": action.p_true,
            "strength": action.strength,
            "confidence": action.confidence,
            "rationale": action.rationale,
        }
    if isinstance(action, ClampNumeric):
        return {
            "type": "ClampNumeric",
            "chunk_id": action.chunk_id,
            "target": action.target,
            "min": action.min,
            "max": action.max,
            "confidence": action.confidence,
            "rationale": action.rationale,
        }
    raise RulesProposalError(
        f"The rules backend never emits {type(action).__name__} actions."
    )


def _contributor_record(candidate: _Candidate) -> dict[str, object]:
    return {
        "layer": candidate.layer,
        "rationale": candidate.action.rationale,
        "decision_id": candidate.decision_id,
        "evaluation_id": candidate.evaluation_id,
    }


def _global_catalog_inversion(
    surface_index: ActionSurfaceIndex, *, required: bool
) -> tuple[CategoricalTarget | None, dict[str, int]]:
    """Return the global algorithm target and its strict label inversion."""

    global_targets = [
        target
        for target in surface_index.targets
        if isinstance(target, CategoricalTarget)
        and target.target == ALGORITHM_GLOBAL_TARGET
    ]
    if not global_targets:
        if required:
            raise RulesProposalError(
                f"The action surface has no {ALGORITHM_GLOBAL_TARGET} "
                "categorical target, so component-layer guidance cannot be "
                "expressed. This is a configuration error, not an "
                "abstention."
            )
        return None, {}
    if len(global_targets) > 1:
        raise RulesProposalError(
            f"The action surface exposes {len(global_targets)} "
            f"{ALGORITHM_GLOBAL_TARGET} targets; expected exactly one."
        )
    target = global_targets[0]
    inversion: dict[str, int] = {}
    for entry in target.option_catalog:
        if entry.label is None:
            raise RulesProposalError(
                f"{ALGORITHM_GLOBAL_TARGET} option {entry.option_idx} has no "
                "label; the global catalog cannot be inverted."
            )
        if entry.label in inversion:
            raise RulesProposalError(
                f"{ALGORITHM_GLOBAL_TARGET} catalog label {entry.label!r} is "
                "duplicated; the global catalog cannot be inverted."
            )
        inversion[entry.label] = entry.option_idx
    return target, inversion


class RulesProposer:
    """Deterministic negative-guidance proposer.

    Composes up to four layers through the validated marginal action
    channel: the packaged static component table (L1, ``rules`` arm only),
    cumulative online component failure rates (L2), cumulative online
    parameter-option failure rates from sampler traces (L3), and the
    precision-first constraint parser (L4). The proposer is stateless:
    identical inputs produce byte-identical envelope and summary payloads.

    Successful evaluations appear only in failure-rate denominators.
    Fitness and every other performance outcome are never read. The
    proposer never emits ``PreferCategorical``.
    """

    def __init__(self, *, static_table: RulesTable | None) -> None:
        if static_table is not None and len(static_table.entries) != STATIC_TOP_N:
            raise RulesProposalError(
                f"The static rules table must contain exactly {STATIC_TOP_N} "
                f"entries (got {len(static_table.entries)})."
            )
        self._static_table = static_table

    @property
    def backend_name(self) -> str:
        """Return the configured backend name for telemetry."""

        return "rules" if self._static_table is not None else "rules_online"

    def propose(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        evidence: Sequence[PipelineEvidence],
        run_id: str,
        generation: int,
    ) -> RulesProposalResult:
        """Build the deterministic action envelope for one generation.

        ``evidence`` must contain completed prior generations only; that
        contract belongs to the generator and no additional generation
        filtering happens here.
        """

        failures = sorted(
            (item for item in evidence if item.is_failure),
            key=lambda item: (item.generation, item.evaluation_id),
        )
        successes = [item for item in evidence if item.is_success]

        candidates: list[_Candidate] = []
        static_skips: list[dict[str, object]] = []
        component_skips: list[dict[str, object]] = []
        option_skips: list[dict[str, object]] = []

        # --- L2 selection (needed before grounding so the global-target
        # requirement can be decided).
        component_exposures: dict[tuple[str, ...] | tuple[str, int, str], list[int]]
        component_exposures = {}
        for item in failures:
            for name in _top_level_component_names(item.pipeline_json):
                component_exposures.setdefault((name,), [0, 0])[0] += 1
        for item in successes:
            for name in _top_level_component_names(item.pipeline_json):
                component_exposures.setdefault((name,), [0, 0])[1] += 1
        component_selections, component_eligible = _rate_ranked_selections(
            component_exposures,
            minimum_failures=ONLINE_COMPONENT_MINIMUM_FAILURES,
            top_n=ONLINE_COMPONENT_TOP_N,
        )

        needs_global = self._static_table is not None or bool(component_selections)
        _, global_inversion = _global_catalog_inversion(
            surface_index, required=needs_global
        )

        # --- L1: static component avoids at their recorded tiers. The
        # backend is dataset-agnostic: a table component absent from the
        # current run's catalog is skipped with a typed audit record, never
        # assumed present.
        static_selection_summary: list[dict[str, object]] = []
        if self._static_table is not None:
            for rank, entry in enumerate(self._static_table.entries, start=1):
                static_selection_summary.append(
                    {
                        "component": entry.component,
                        "failure_count": entry.failure_count,
                        "success_count": entry.success_count,
                        "failure_rate": entry.failure_rate,
                        "rank": rank,
                        "strength": entry.strength,
                        "option_idx": global_inversion.get(entry.component),
                        "provenance": "packaged_static_table",
                    }
                )
                option_idx = global_inversion.get(entry.component)
                if option_idx is None:
                    static_skips.append(
                        {
                            "component": entry.component,
                            "reason": "component_not_in_catalog",
                        }
                    )
                    continue
                candidates.append(
                    _Candidate(
                        action=AvoidCategorical(
                            type="AvoidCategorical",
                            chunk_id=surface_index.chunks[0].chunk_id,
                            target=ALGORITHM_GLOBAL_TARGET,
                            option_idx=option_idx,
                            strength=entry.strength,
                            confidence=1.0,
                            rationale=(f"rules static component {entry.component}"),
                        ),
                        layer=_LAYER_STATIC,
                        rank=rank,
                        evaluation_id=None,
                        pattern_id=None,
                        decision_id=None,
                    )
                )

        # --- L2: online component avoids.
        component_selection_summary: list[dict[str, object]] = []
        for selection in component_selections:
            component = str(selection.key[0])
            component_selection_summary.append(
                {
                    "component": component,
                    "failure_count": selection.failure_count,
                    "success_count": selection.success_count,
                    "failure_rate": selection.failure_rate,
                    "rank": selection.rank,
                    "strength": selection.strength,
                    "option_idx": global_inversion.get(component),
                    "provenance": "online_evidence",
                }
            )
            option_idx = global_inversion.get(component)
            if option_idx is None:
                component_skips.append(
                    {
                        "component": component,
                        "reason": "component_not_in_catalog",
                    }
                )
                continue
            candidates.append(
                _Candidate(
                    action=AvoidCategorical(
                        type="AvoidCategorical",
                        chunk_id=surface_index.chunks[0].chunk_id,
                        target=ALGORITHM_GLOBAL_TARGET,
                        option_idx=option_idx,
                        strength=selection.strength,
                        confidence=1.0,
                        rationale=f"rules online component {component}",
                    ),
                    layer=_LAYER_ONLINE_COMPONENTS,
                    rank=selection.rank,
                    evaluation_id=None,
                    pattern_id=None,
                    decision_id=None,
                )
            )

        # --- L3: online parameter-option guidance from sampler traces.
        option_exposures: dict[tuple[str, ...] | tuple[str, int, str], list[int]]
        option_exposures = {}
        for item in failures:
            for key in _evaluation_option_keys(item.sampler_trace):
                option_exposures.setdefault(key, [0, 0])[0] += 1
        for item in successes:
            for key in _evaluation_option_keys(item.sampler_trace):
                option_exposures.setdefault(key, [0, 0])[1] += 1
        option_selections, option_eligible = _rate_ranked_selections(
            option_exposures,
            minimum_failures=ONLINE_OPTION_MINIMUM_FAILURES,
            top_n=ONLINE_OPTION_TOP_N,
        )

        targets_by_handle: dict[str, list[ActionTarget]] = {}
        for target in surface_index.targets:
            targets_by_handle.setdefault(target.target, []).append(target)

        option_selection_summary: list[dict[str, object]] = []
        for selection in option_selections:
            handle, option_key, kind = (
                str(selection.key[0]),
                int(selection.key[1]),
                str(selection.key[2]),
            )
            option_selection_summary.append(
                {
                    "handle": handle,
                    "option_key": option_key,
                    "kind": kind,
                    "failure_count": selection.failure_count,
                    "success_count": selection.success_count,
                    "failure_rate": selection.failure_rate,
                    "rank": selection.rank,
                    "strength": selection.strength,
                    "provenance": "online_evidence",
                }
            )
            surface_targets = targets_by_handle.get(handle)
            if not surface_targets:
                option_skips.append(
                    {
                        "handle": handle,
                        "option_key": option_key,
                        "reason": "handle_not_on_surface",
                    }
                )
                continue
            if len(surface_targets) > 1:
                option_skips.append(
                    {
                        "handle": handle,
                        "option_key": option_key,
                        "reason": "ambiguous_handle",
                    }
                )
                continue
            target = surface_targets[0]
            action: Action
            if kind == "categorical":
                if not isinstance(target, CategoricalTarget):
                    option_skips.append(
                        {
                            "handle": handle,
                            "option_key": option_key,
                            "reason": "target_kind_mismatch",
                        }
                    )
                    continue
                if option_key >= target.n_options:
                    option_skips.append(
                        {
                            "handle": handle,
                            "option_key": option_key,
                            "reason": "option_out_of_range",
                        }
                    )
                    continue
                action = AvoidCategorical(
                    type="AvoidCategorical",
                    chunk_id=target.chunk_id,
                    target=handle,
                    option_idx=option_key,
                    strength=selection.strength,
                    confidence=1.0,
                    rationale=f"rules online option {handle}[{option_key}]",
                )
            else:
                if not isinstance(target, BooleanTarget):
                    option_skips.append(
                        {
                            "handle": handle,
                            "option_key": option_key,
                            "reason": "target_kind_mismatch",
                        }
                    )
                    continue
                action = SetBooleanPrior(
                    type="SetBooleanPrior",
                    chunk_id=target.chunk_id,
                    target=handle,
                    p_true=boolean_prior_for_strength(
                        selection.strength,
                        toward_true=option_key == 0,
                    ),
                    strength=selection.strength,
                    confidence=1.0,
                    rationale=f"rules online option {handle}[{option_key}]",
                )
            candidates.append(
                _Candidate(
                    action=action,
                    layer=_LAYER_ONLINE_OPTIONS,
                    rank=selection.rank,
                    evaluation_id=None,
                    pattern_id=None,
                    decision_id=None,
                )
            )

        # --- L4: parse every failed message; count decisions even when no
        # action is produced.
        clause_records: list[dict[str, object]] = []
        abstention_counts: dict[str, int] = {}
        matched_constraint_count = 0
        grounded_count = 0
        parser_action_count = 0
        for item in failures:
            guidance = parse_and_compile_message(
                evidence=item, surface_index=surface_index
            )
            parse_result = guidance.parse_result
            matched_constraint_count += len(parse_result.constraints)
            for abstention in parse_result.abstentions:
                abstention_counts[abstention.reason_code] = (
                    abstention_counts.get(abstention.reason_code, 0) + 1
                )
            decision_records: list[dict[str, object]] = []
            for constraint, decision in zip(
                parse_result.constraints, guidance.decisions, strict=True
            ):
                decision_records.append(
                    {
                        "decision_id": constraint.decision_id,
                        "pattern_id": constraint.pattern_id,
                        "outcome": decision.outcome,
                        "reason_code": decision.reason_code,
                        "target": decision.target,
                        "source_spans": [
                            list(span) for span in constraint.source_spans
                        ],
                    }
                )
                if decision.outcome != "action" or decision.action is None:
                    abstention_counts[decision.reason_code] = (
                        abstention_counts.get(decision.reason_code, 0) + 1
                    )
                    continue
                grounded_count += 1
                parser_action_count += 1
                candidates.append(
                    _Candidate(
                        action=decision.action,
                        layer=_LAYER_PARSER,
                        rank=0,
                        evaluation_id=item.evaluation_id,
                        pattern_id=constraint.pattern_id,
                        decision_id=constraint.decision_id,
                    )
                )
            clause_records.append(
                {
                    "evaluation_id": item.evaluation_id,
                    "generation": item.generation,
                    "matched_pattern_ids": list(parse_result.matched_pattern_ids),
                    "suppressed_pattern_ids": list(parse_result.suppressed_pattern_ids),
                    "parse_abstentions": [
                        {
                            "decision_id": abstention.decision_id,
                            "reason_code": abstention.reason_code,
                            "matched_pattern_ids": list(abstention.matched_pattern_ids),
                            "source_spans": [
                                list(span) for span in abstention.source_spans
                            ],
                        }
                        for abstention in parse_result.abstentions
                    ],
                    "decisions": decision_records,
                }
            )

        # --- Compose before budgeting.
        composed, duplicates, merges, conflicts = _compose_candidates(candidates)

        static_actions = sorted(
            (c for c in composed if c.layer == _LAYER_STATIC),
            key=lambda c: c.rank,
        )
        component_actions = sorted(
            (c for c in composed if c.layer == _LAYER_ONLINE_COMPONENTS),
            key=lambda c: c.rank,
        )
        option_actions = sorted(
            (c for c in composed if c.layer == _LAYER_ONLINE_OPTIONS),
            key=lambda c: c.rank,
        )
        parser_actions = sorted(
            (c for c in composed if c.layer == _LAYER_PARSER),
            key=lambda c: (
                -len(c.support_ids),
                c.min_pattern_id,
                c.action.target,
                json.dumps(_action_payload(c.action), sort_keys=True),
            ),
        )

        reserved = static_actions + component_actions + option_actions
        max_actions = surface_index.budgets.max_actions
        if max_actions < len(reserved):
            raise RulesProposalError(
                f"The configured action budget max_actions={max_actions} "
                f"cannot accommodate the {len(reserved)} defining-layer "
                "actions (static + online components + online options). "
                "Raise budgets.max_actions; the defining layers must never "
                "be silently truncated."
            )
        parser_slots = max_actions - len(reserved)
        submitted_parser = parser_actions[:parser_slots]
        dropped_parser = parser_actions[parser_slots:]

        submitted = reserved + submitted_parser
        action_payloads = [_action_payload(c.action) for c in submitted]

        envelope_payload: dict[str, object] = {
            "schema_version": _ENVELOPE_SCHEMA_VERSION,
            "run_id": run_id,
            "generation": generation,
            "actions": action_payloads,
            "constraints": [],
            "notes": (
                f"rules proposer: {len(submitted)} actions "
                f"(static {len(static_actions)}, "
                f"online components {len(component_actions)}, "
                f"online options {len(option_actions)}, "
                f"parser {len(submitted_parser)})"
            ),
        }
        envelope_sha256 = hashlib.sha256(
            json.dumps(envelope_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

        candidate_counts = {
            _LAYER_STATIC: sum(1 for c in candidates if c.layer == _LAYER_STATIC),
            _LAYER_ONLINE_COMPONENTS: sum(
                1 for c in candidates if c.layer == _LAYER_ONLINE_COMPONENTS
            ),
            _LAYER_ONLINE_OPTIONS: sum(
                1 for c in candidates if c.layer == _LAYER_ONLINE_OPTIONS
            ),
            _LAYER_PARSER: sum(1 for c in candidates if c.layer == _LAYER_PARSER),
        }

        summary_payload: dict[str, object] = {
            "schema_version": _RULES_SUMMARY_SCHEMA_VERSION,
            "backend": self.backend_name,
            "run_id": run_id,
            "generation": generation,
            "static_table": {
                "present": self._static_table is not None,
                "corpus_fingerprint": (
                    self._static_table.corpus_fingerprint
                    if self._static_table is not None
                    else None
                ),
            },
            "evidence": {
                "generations": sorted({item.generation for item in evidence}),
                "evaluations": len(evidence),
                "failures": len(failures),
                "successes": len(successes),
            },
            "static_selection": static_selection_summary,
            "online_component_selection": component_selection_summary,
            "online_component_eligible": [
                {
                    "component": str(selection.key[0]),
                    "failure_count": selection.failure_count,
                    "success_count": selection.success_count,
                    "failure_rate": selection.failure_rate,
                    "rank": selection.rank,
                    "strength": selection.strength,
                }
                for selection in component_eligible
            ],
            "online_option_selection": option_selection_summary,
            "online_option_eligible": [
                {
                    "handle": str(selection.key[0]),
                    "option_key": int(selection.key[1]),
                    "kind": str(selection.key[2]),
                    "failure_count": selection.failure_count,
                    "success_count": selection.success_count,
                    "failure_rate": selection.failure_rate,
                    "rank": selection.rank,
                    "strength": selection.strength,
                }
                for selection in option_eligible
            ],
            "parser": {
                "messages_parsed": len(failures),
                "clause_decisions": clause_records,
                "reconciliation": {
                    "matched_constraints": matched_constraint_count,
                    "actions_compiled": parser_action_count,
                    "grounded_actions": grounded_count,
                    "abstentions_by_reason": dict(sorted(abstention_counts.items())),
                },
            },
            "candidates": candidate_counts,
            "composition": {
                "duplicates_collapsed": duplicates,
                "merged": merges,
                "conflicts": conflicts,
            },
            "audits": {
                "static_component_skips": static_skips,
                "online_component_skips": component_skips,
                "online_option_skips": option_skips,
            },
            "budget": {
                "max_actions": max_actions,
                "reserved": len(reserved),
                "parser_slots": parser_slots,
                "parser_submitted": len(submitted_parser),
                "parser_dropped": [
                    {
                        "type": _action_payload(c.action)["type"],
                        "target": c.action.target,
                        "identity": _identity_str(_action_identity(c.action)),
                        "support": len(c.support_ids),
                        "support_evaluation_ids": list(c.support_ids),
                        "min_pattern_id": c.min_pattern_id,
                        "reason": "budget_exceeded",
                    }
                    for c in dropped_parser
                ],
            },
            "actions_by_layer": {
                _LAYER_STATIC: [_action_payload(c.action) for c in static_actions],
                _LAYER_ONLINE_COMPONENTS: [
                    _action_payload(c.action) for c in component_actions
                ],
                _LAYER_ONLINE_OPTIONS: [
                    _action_payload(c.action) for c in option_actions
                ],
                _LAYER_PARSER: [
                    {
                        **_action_payload(c.action),
                        "support": len(c.support_ids),
                        "support_evaluation_ids": list(c.support_ids),
                        "min_pattern_id": c.min_pattern_id,
                        "decision_ids": list(c.decision_ids),
                    }
                    for c in submitted_parser
                ],
            },
            "composed_action_count": len(composed),
            "submitted_action_count": len(submitted),
            "envelope_sha256": envelope_sha256,
        }
        return RulesProposalResult(
            envelope_payload=envelope_payload,
            summary_payload=summary_payload,
        )


def _compose_candidates(
    candidates: Sequence[_Candidate],
) -> tuple[
    list[_ComposedAction],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Collapse, merge, or conflict-drop same-identity candidates.

    Returns ``(composed, duplicates_collapsed, merged, conflicts)``. No
    conflict is resolved by latest-message wins, majority vote, fitness, or
    randomness: opposing Boolean requirements and empty clamp intersections
    drop every contributor with an audited record.
    """

    groups: dict[tuple[object, ...], list[_Candidate]] = {}
    for candidate in candidates:
        groups.setdefault(_action_identity(candidate.action), []).append(candidate)

    composed: list[_ComposedAction] = []
    duplicates: list[dict[str, object]] = []
    merges: list[dict[str, object]] = []
    conflicts: list[dict[str, object]] = []

    for identity, group in groups.items():
        ordered = sorted(
            group,
            key=lambda c: (
                _LAYER_PRIORITY[c.layer],
                c.rank,
                c.decision_id or "",
                c.action.rationale or "",
            ),
        )
        survivor = ordered[0]
        support_ids = tuple(
            sorted({c.evaluation_id for c in ordered if c.evaluation_id})
        )
        pattern_ids = sorted({c.pattern_id for c in ordered if c.pattern_id})
        min_pattern_id = pattern_ids[0] if pattern_ids else ""
        decision_ids = tuple(sorted({c.decision_id for c in ordered if c.decision_id}))

        first_action = survivor.action
        if isinstance(first_action, ClampNumeric):
            clamp_actions = [c.action for c in ordered]
            low = max(
                action.min
                for action in clamp_actions
                if isinstance(action, ClampNumeric)
            )
            high = min(
                action.max
                for action in clamp_actions
                if isinstance(action, ClampNumeric)
            )
            if low > high:
                conflicts.append(
                    {
                        "identity": _identity_str(identity),
                        "reason": "conflicting_constraints",
                        "contributors": [_contributor_record(c) for c in ordered],
                    }
                )
                continue
            bounds = {
                (action.min, action.max)
                for action in clamp_actions
                if isinstance(action, ClampNumeric)
            }
            if len(ordered) > 1 and len(bounds) == 1:
                duplicates.append(
                    {
                        "identity": _identity_str(identity),
                        "survivor": _contributor_record(survivor),
                        "dropped": [_contributor_record(c) for c in ordered[1:]],
                    }
                )
            elif len(bounds) > 1:
                merge_survivor = min(ordered, key=lambda c: c.decision_id or "")
                merges.append(
                    {
                        "identity": _identity_str(identity),
                        "surviving_decision_id": merge_survivor.decision_id,
                        "min": low,
                        "max": high,
                        "merged_away": [
                            {
                                "decision_id": c.decision_id,
                                "layer": c.layer,
                            }
                            for c in ordered
                            if c is not merge_survivor
                        ],
                    }
                )
                survivor = merge_survivor
            merged_clamp = survivor.action
            if not isinstance(merged_clamp, ClampNumeric):
                raise RulesProposalError(
                    "Internal composition error: clamp group survivor is "
                    f"{type(merged_clamp).__name__}."
                )
            composed.append(
                _ComposedAction(
                    action=replace(merged_clamp, min=low, max=high),
                    layer=survivor.layer,
                    rank=survivor.rank,
                    support_ids=support_ids,
                    min_pattern_id=min_pattern_id,
                    decision_ids=decision_ids,
                )
            )
            continue

        if isinstance(first_action, SetBooleanPrior):
            bool_actions = [
                c.action for c in ordered if isinstance(c.action, SetBooleanPrior)
            ]
            directions = {action.p_true > 0.5 for action in bool_actions}
            if len(directions) > 1:
                conflicts.append(
                    {
                        "identity": _identity_str(identity),
                        "reason": "conflicting_constraints",
                        "contributors": [_contributor_record(c) for c in ordered],
                    }
                )
                continue
            toward_true = directions.pop()
            strongest = max(
                (action.strength for action in bool_actions),
                key=lambda s: _STRENGTH_PRIORITY[s],
            )
            if len(ordered) > 1:
                duplicates.append(
                    {
                        "identity": _identity_str(identity),
                        "survivor": _contributor_record(survivor),
                        "dropped": [_contributor_record(c) for c in ordered[1:]],
                    }
                )
            survivor_bool = survivor.action
            if not isinstance(survivor_bool, SetBooleanPrior):
                raise RulesProposalError(
                    "Internal composition error: boolean group survivor is "
                    f"{type(survivor_bool).__name__}."
                )
            composed.append(
                _ComposedAction(
                    action=replace(
                        survivor_bool,
                        strength=strongest,
                        p_true=boolean_prior_for_strength(
                            strongest, toward_true=toward_true
                        ),
                    ),
                    layer=survivor.layer,
                    rank=survivor.rank,
                    support_ids=support_ids,
                    min_pattern_id=min_pattern_id,
                    decision_ids=decision_ids,
                )
            )
            continue

        avoid_actions = [
            c.action for c in ordered if isinstance(c.action, AvoidCategorical)
        ]
        strongest = max(
            (action.strength for action in avoid_actions),
            key=lambda s: _STRENGTH_PRIORITY[s],
        )
        if len(ordered) > 1:
            duplicates.append(
                {
                    "identity": _identity_str(identity),
                    "survivor": _contributor_record(survivor),
                    "dropped": [_contributor_record(c) for c in ordered[1:]],
                }
            )
        survivor_avoid = survivor.action
        if not isinstance(survivor_avoid, AvoidCategorical):
            raise RulesProposalError(
                "Internal composition error: categorical group survivor is "
                f"{type(survivor_avoid).__name__}."
            )
        composed.append(
            _ComposedAction(
                action=replace(survivor_avoid, strength=strongest),
                layer=survivor.layer,
                rank=survivor.rank,
                support_ids=support_ids,
                min_pattern_id=min_pattern_id,
                decision_ids=decision_ids,
            )
        )

    return composed, duplicates, merges, conflicts
