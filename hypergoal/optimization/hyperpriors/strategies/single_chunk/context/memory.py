"""Deterministic continuity-memory helpers for single-chunk Hyperpriors."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hypergoal.optimization.hyperpriors.actions.validate import (
        ActionValidationResult,
    )

_FORBIDDEN_MEMORY_TOKENS = (
    "chunk_id",
    "option_idx",
    '"alpha"',
    "alpha=",
    "weight=",
    '"blend"',
    '"max_actions"',
)


@dataclass(frozen=True, slots=True)
class PriorMemoryEntry:
    generation: int
    summary: str
    observed_generation: int | None = None
    generation_best_fitness: float | None = None
    best_so_far_fitness: float | None = None


def load_prior_memories(
    *,
    artifacts_root: Path,
    generation: int,
    limit: int,
) -> tuple[PriorMemoryEntry, ...]:
    if limit < 1:
        raise ValueError("limit must be >= 1.")
    collected: list[PriorMemoryEntry] = []
    root = artifacts_root / "hyperpriors"
    for previous_generation in range(generation - 1, -1, -1):
        decision_path = (
            root
            / f"gen_{previous_generation:04d}"
            / "generation_memory"
            / "decision.json"
        )
        if not decision_path.exists():
            continue
        payload = json.loads(decision_path.read_text(encoding="utf-8"))
        summary = payload.get("continuity_summary")
        if not isinstance(summary, str) or not summary.strip():
            continue
        observed_generation_raw = payload.get("observed_generation")
        generation_best_raw = payload.get("generation_best_fitness")
        best_so_far_raw = payload.get("best_so_far_fitness")
        collected.append(
            PriorMemoryEntry(
                generation=previous_generation,
                summary=summary.strip(),
                observed_generation=(
                    int(observed_generation_raw)
                    if isinstance(observed_generation_raw, int)
                    else None
                ),
                generation_best_fitness=(
                    float(generation_best_raw)
                    if isinstance(generation_best_raw, (int, float))
                    else None
                ),
                best_so_far_fitness=(
                    float(best_so_far_raw)
                    if isinstance(best_so_far_raw, (int, float))
                    else None
                ),
            )
        )
        if len(collected) >= limit:
            break
    return tuple(reversed(collected))


def render_prior_memories(
    prior_memories: tuple[PriorMemoryEntry, ...],
    *,
    current_generation: int,
) -> str:
    if not prior_memories:
        return "No prior continuity records."
    gens = [entry.generation for entry in prior_memories]
    first, last = gens[0], gens[-1]
    if current_generation <= 1 or (first == 0 and last == current_generation - 1):
        header = f"Showing decision gens {first}–{last} of {current_generation}:"
    elif first == 0:
        header = (
            f"Showing decision gens {first}–{last} of {current_generation}; "
            f"decision gens {last + 1}–{current_generation - 1} omitted:"
        )
    else:
        header = (
            f"Showing decision gens {first}–{last} of {current_generation}; "
            f"decision gens 0–{first - 1} omitted:"
        )
    lines = [header]
    for entry in prior_memories:
        lines.append(f"- [{_render_prior_memory_tag(entry)}] {entry.summary}")
    return "\n".join(lines)


def build_generation_memory_payload(
    *,
    generation: int,
    analysis_payload: Mapping[str, object] | None,
    validation: ActionValidationResult,
    observed_generation: int | None,
    generation_best_fitness: float | None,
    best_so_far_fitness: float | None,
) -> dict[str, object]:
    summary = _build_continuity_summary(
        generation=generation,
        analysis_payload=analysis_payload,
        validation=validation,
        observed_generation=observed_generation,
        generation_best_fitness=generation_best_fitness,
        best_so_far_fitness=best_so_far_fitness,
    )
    lowered = summary.lower()
    for token in _FORBIDDEN_MEMORY_TOKENS:
        if token.lower() in lowered:
            raise ValueError(
                "single-chunk continuity_summary must not contain runtime-owned tokens."
            )
    payload: dict[str, object] = {
        "reasoning": (
            "Deterministic continuity summary built from resolved claims, accepted actions, and latest observed fitness."
        ),
        "continuity_summary": summary,
    }
    if observed_generation is not None:
        payload["observed_generation"] = observed_generation
    if generation_best_fitness is not None:
        payload["generation_best_fitness"] = generation_best_fitness
    if best_so_far_fitness is not None:
        payload["best_so_far_fitness"] = best_so_far_fitness
    return payload


def _build_continuity_summary(
    *,
    generation: int,
    analysis_payload: Mapping[str, object] | None,
    validation: "ActionValidationResult",
    observed_generation: int | None,
    generation_best_fitness: float | None,
    best_so_far_fitness: float | None,
) -> str:
    payload = analysis_payload if isinstance(analysis_payload, Mapping) else {}
    resolved_counts = {
        "exploit": _resolved_count(payload, "resolved_exploit_claims"),
        "explore": _resolved_count(payload, "resolved_explore_claims"),
    }
    top_targets = _top_targets(validation=validation)
    accepted_types = Counter(
        type(action).__name__ for action in validation.accepted_actions
    )
    action_fragment = (
        ", ".join(
            f"{action_type}={count}"
            for action_type, count in sorted(accepted_types.items())
        )
        if accepted_types
        else "no accepted actions"
    )
    focus_fragment = ", ".join(top_targets) if top_targets else "no single target"
    lines = [
        (
            f"Decision gen {generation} concentrated single-chunk guidance on {focus_fragment} "
            f"with {len(validation.accepted_actions)} accepted actions ({action_fragment})."
        ),
        (
            "Resolved claims: "
            f"exploit={resolved_counts['exploit']}, "
            f"explore={resolved_counts['explore']}."
        ),
    ]
    if observed_generation is not None:
        observed_fragment = (
            f"The latest observed generation was gen {observed_generation}"
        )
        if generation_best_fitness is not None:
            observed_fragment += f" with best_f1={generation_best_fitness:.3f}"
        if best_so_far_fitness is not None:
            observed_fragment += f" and best_so_far_f1={best_so_far_fitness:.3f}"
        observed_fragment += "."
        lines.append(observed_fragment)
    return " ".join(lines)


def _resolved_count(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, list):
        return 0
    return len([item for item in value if isinstance(item, Mapping)])


def _top_targets(*, validation: "ActionValidationResult") -> tuple[str, ...]:
    counter: Counter[str] = Counter()
    for action in validation.accepted_actions:
        target = getattr(action, "target", None)
        if isinstance(target, str):
            counter[target] += 1
    return tuple(
        target
        for target, _count in sorted(
            counter.items(),
            key=lambda item: (-item[1], item[0]),
        )[:3]
    )


def _render_prior_memory_tag(entry: PriorMemoryEntry) -> str:
    fragments = [f"decision gen {entry.generation}"]
    if (
        entry.observed_generation is not None
        and entry.generation_best_fitness is not None
    ):
        fragments.append(
            f"observed gen {entry.observed_generation} best_f1={entry.generation_best_fitness:.3f}"
        )
    elif entry.observed_generation is not None:
        fragments.append(f"observed gen {entry.observed_generation}")
    elif entry.generation_best_fitness is not None:
        fragments.append(f"generation best_f1={entry.generation_best_fitness:.3f}")
    elif entry.best_so_far_fitness is not None:
        fragments.append(f"best_so_far_f1={entry.best_so_far_fitness:.3f}")
    else:
        fragments.append("no prior evidence")
    return " | ".join(fragments)
