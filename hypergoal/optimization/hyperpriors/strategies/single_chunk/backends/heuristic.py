"""Deterministic heuristic proposer for Single-Chunk strategy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from hypergoal.core.grammar.prefix_graph import END
from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceIndex,
    CategoricalTarget,
)

_ENVELOPE_SCHEMA_VERSION = "hyperpriors.action_envelope.tier1"
_ALGORITHM_GLOBAL_TARGET = "__ALGORITHM_GLOBAL__"
# Trace methods whose handle names a surface categorical target and whose value is
# that target's option index: parameter categoricals and grammar OneOf selectors
# (core/grammar/cfg.py records OneOf heads as "choice"; the PGE learner reads the
# same pair, search/learning.py).
_PARAMETER_TRACE_METHODS = frozenset({"categorical", "choice"})
# Algorithm-successor decisions: handle "STRUCT.NEXT|<prev>", label = class name of
# the chosen algorithm, or repr(END) when the pipeline stops there. The value is an
# index into the per-node successor list, not into __ALGORITHM_GLOBAL__.
_STRUCTURE_TRACE_METHOD = "weighted_choice"
_STRUCTURE_HANDLE_PREFIX = "STRUCT.NEXT|"
_END_TRACE_LABEL = repr(END)

_Key = TypeVar("_Key", int, str)


class HeuristicProposalError(ValueError):
    """Raised when heuristic evidence cannot be mapped onto the action surface."""


@dataclass(frozen=True, slots=True)
class _Candidate:
    support: int
    target: CategoricalTarget
    option_idx: int
    decision: str


class HeuristicProposer:
    """Deterministic success-mode proposals over every sampled categorical decision.

    One rule for every decision recorded in the successful traces of the evidence
    window: prefer the option chosen strictly most often. Decisions are the
    categorical parameters and OneOf selectors on the surface (one candidate per
    target) and each algorithm-successor point ``STRUCT.NEXT|<prev>`` (mapped by
    label onto ``__ALGORITHM_GLOBAL__``; an algorithm that is the mode at several
    points is proposed once, with its largest support). A tied mode, or a point
    whose mode is ``End``, yields no candidate. Each family is ranked by support,
    then (target, option_idx), and cut to its budget. No RNG, so fixed inputs give
    byte-identical envelopes.
    """

    def __init__(
        self,
        *,
        evidence_window_gens: int,
        max_algorithm_actions: int,
        max_parameter_actions: int,
    ) -> None:
        self._evidence_window_gens = evidence_window_gens
        self._max_algorithm_actions = max_algorithm_actions
        self._max_parameter_actions = max_parameter_actions

    def propose(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        evidence: Sequence[PipelineEvidence],
        run_id: str,
        generation: int,
    ) -> dict[str, object]:
        family_budget = self._max_algorithm_actions + self._max_parameter_actions
        if family_budget > surface_index.budgets.max_actions:
            raise HeuristicProposalError(
                "Heuristic family budgets exceed the surface action budget: "
                f"max_algorithm_actions + max_parameter_actions = {family_budget} > "
                f"max_actions = {surface_index.budgets.max_actions}. Raise "
                "hyperpriors.context.max_actions or lower the family budgets."
            )

        # SamplerTrace is a flat dict with keys "NNNN.method", "NNNN.handle",
        # "NNNN.value" and optionally "NNNN.label".
        option_hits: dict[str, dict[int, int]] = {}
        successor_hits: dict[str, dict[str, int]] = {}
        for ev in evidence:
            if not ev.is_success:
                continue
            trace = ev.sampler_trace
            if not trace:
                continue
            idx = 0
            while True:
                prefix = f"{idx:04d}"
                method = trace.get(f"{prefix}.method")
                if method is None:
                    break
                handle = trace.get(f"{prefix}.handle")
                if method in _PARAMETER_TRACE_METHODS:
                    value = trace.get(f"{prefix}.value")
                    if isinstance(handle, str) and isinstance(value, int):
                        counts = option_hits.setdefault(handle, {})
                        counts[value] = counts.get(value, 0) + 1
                elif (
                    method == _STRUCTURE_TRACE_METHOD
                    and isinstance(handle, str)
                    and handle.startswith(_STRUCTURE_HANDLE_PREFIX)
                ):
                    label = trace.get(f"{prefix}.label")
                    if not isinstance(label, str):
                        raise HeuristicProposalError(
                            f"Structure trace entry {prefix} ({handle!r}) of "
                            f"evaluation {ev.evaluation_id!r} has no label; the "
                            "chosen algorithm cannot be identified."
                        )
                    labels = successor_hits.setdefault(handle, {})
                    labels[label] = labels.get(label, 0) + 1
                idx += 1

        algorithm_candidates = _algorithm_candidates(surface_index, successor_hits)
        parameter_candidates = _parameter_candidates(surface_index, option_hits)
        selected = [
            *algorithm_candidates[: self._max_algorithm_actions],
            *parameter_candidates[: self._max_parameter_actions],
        ]
        actions: list[dict[str, object]] = [
            {
                "type": "PreferCategorical",
                "chunk_id": candidate.target.chunk_id,
                "target": candidate.target.target,
                "option_idx": candidate.option_idx,
                "strength": _strength_from_hits(candidate.support),
                "confidence": 1.0,
                "rationale": (
                    f"heuristic evidence selected option {candidate.option_idx} at "
                    f"{candidate.decision} from {candidate.support} supporting "
                    "successful traces"
                ),
            }
            for candidate in selected
        ]

        return {
            "schema_version": _ENVELOPE_SCHEMA_VERSION,
            "run_id": run_id,
            "generation": generation,
            "actions": actions,
            "constraints": [],
            "notes": (
                f"heuristic proposer: {len(actions)} actions "
                f"({len(algorithm_candidates)} algorithm and "
                f"{len(parameter_candidates)} parameter candidates) from "
                f"{len(evidence)} evidence items"
            ),
        }


def _parameter_candidates(
    surface_index: ActionSurfaceIndex, option_hits: Mapping[str, Mapping[int, int]]
) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for target_spec in surface_index.targets:
        if (
            not isinstance(target_spec, CategoricalTarget)
            or target_spec.target_family != "parameter"
        ):
            continue
        hits = option_hits.get(target_spec.target)
        if not hits:
            continue
        out_of_range = sorted(v for v in hits if not 0 <= v < target_spec.n_options)
        if out_of_range:
            raise HeuristicProposalError(
                f"Traced option indices {out_of_range} are outside the "
                f"{target_spec.n_options}-option catalog of {target_spec.target!r}."
            )
        mode = _unique_mode(hits)
        if mode is None:
            continue
        option_idx, support = mode
        candidates.append(
            _Candidate(
                support=support,
                target=target_spec,
                option_idx=option_idx,
                decision=target_spec.target,
            )
        )
    candidates.sort(key=lambda c: (-c.support, c.target.target, c.option_idx))
    return candidates


def _algorithm_candidates(
    surface_index: ActionSurfaceIndex,
    successor_hits: Mapping[str, Mapping[str, int]],
) -> list[_Candidate]:
    if not successor_hits:
        return []
    global_targets = [
        target
        for target in surface_index.targets
        if isinstance(target, CategoricalTarget)
        and target.target == _ALGORITHM_GLOBAL_TARGET
    ]
    if len(global_targets) != 1:
        raise HeuristicProposalError(
            f"Expected exactly one {_ALGORITHM_GLOBAL_TARGET} target on the surface "
            f"(got {len(global_targets)}); algorithm evidence cannot be expressed."
        )
    global_target = global_targets[0]
    option_idx_by_label: dict[str, int] = {}
    for entry in global_target.option_catalog:
        if entry.label is None or entry.label in option_idx_by_label:
            raise HeuristicProposalError(
                f"{_ALGORITHM_GLOBAL_TARGET} option {entry.option_idx} has a missing "
                f"or duplicated label ({entry.label!r}); the catalog cannot be "
                "inverted."
            )
        option_idx_by_label[entry.label] = entry.option_idx

    best_by_option: dict[int, _Candidate] = {}
    for handle in sorted(successor_hits):
        labels = successor_hits[handle]
        unknown = sorted(
            label
            for label in labels
            if label != _END_TRACE_LABEL and label not in option_idx_by_label
        )
        if unknown:
            raise HeuristicProposalError(
                f"Traced successors {unknown} at {handle!r} are not options of "
                f"{_ALGORITHM_GLOBAL_TARGET}."
            )
        mode = _unique_mode(labels)
        if mode is None or mode[0] == _END_TRACE_LABEL:
            continue
        label, support = mode
        option_idx = option_idx_by_label[label]
        current = best_by_option.get(option_idx)
        if current is None or support > current.support:
            best_by_option[option_idx] = _Candidate(
                support=support,
                target=global_target,
                option_idx=option_idx,
                decision=handle,
            )
    return sorted(best_by_option.values(), key=lambda c: (-c.support, c.option_idx))


def _unique_mode(counts: Mapping[_Key, int]) -> tuple[_Key, int] | None:
    """Return the strictly most frequent key and its count, or None on a tie."""

    best = max(counts.values())
    winners = [key for key, count in counts.items() if count == best]
    if len(winners) != 1:
        return None
    return winners[0], best


def _strength_from_hits(hit_count: int) -> str:
    if hit_count >= 4:
        return "strong"
    if hit_count >= 2:
        return "moderate"
    return "weak"
