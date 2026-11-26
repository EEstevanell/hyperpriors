"""Generation-memory helpers for hierarchical hyperpriors."""

from __future__ import annotations

import json
from pathlib import Path
import re

from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    GenerationMemoryRecord,
    PriorMemoryEntry,
)

# Runtime identifiers that must not leak into continuity text. They are matched as whole
# identifiers, so parameter names that merely contain them (``force_alpha=``) pass.
_FORBIDDEN_MEMORY_TOKENS = ("chunk_id", "option_idx", '"max_actions"')
_FORBIDDEN_MEMORY_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    + "|".join(re.escape(token) for token in _FORBIDDEN_MEMORY_TOKENS)
    + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def load_prior_memories(
    *,
    artifacts_root: Path,
    generation: int,
    limit: int,
) -> tuple[PriorMemoryEntry, ...]:
    """Load up to ``limit`` prior continuity summaries, oldest to newest.

    Generations without a ``decision.json`` (memory disabled, or a memory output that
    failed validation) are skipped.
    """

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
        if isinstance(summary, str) and summary.strip():
            raw_observed_generation = payload.get("observed_generation")
            observed_generation = (
                int(raw_observed_generation)
                if isinstance(raw_observed_generation, int)
                else (previous_generation - 1 if previous_generation > 0 else None)
            )
            raw_generation_best = payload.get("generation_best_fitness")
            generation_best_fitness = (
                float(raw_generation_best)
                if isinstance(raw_generation_best, (int, float))
                else None
            )
            raw_fitness = payload.get("best_so_far_fitness")
            best_fitness = (
                float(raw_fitness) if isinstance(raw_fitness, (int, float)) else None
            )
            collected.append(
                PriorMemoryEntry(
                    generation=previous_generation,
                    summary=summary.strip(),
                    observed_generation=observed_generation,
                    generation_best_fitness=generation_best_fitness,
                    best_so_far_fitness=best_fitness,
                )
            )
        if len(collected) >= limit:
            break
    return tuple(reversed(collected))


def validate_generation_memory_payload(
    *,
    payload: dict[str, object],
    cluster_assessment_summary: str,
    algorithm_assessment_summary: str,
    parameter_refinement_summary: str,
) -> GenerationMemoryRecord:
    """Validate the memory-stage payload and combine it with stage-owned summaries."""

    reasoning = payload.get("reasoning")
    continuity_summary = payload.get("continuity_summary")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise HierarchicalStageValidationError(
            "generation_memory reasoning must be a non-empty string.",
            details={"payload": payload},
        )
    if not isinstance(continuity_summary, str) or not continuity_summary.strip():
        raise HierarchicalStageValidationError(
            "generation_memory continuity_summary must be a non-empty string.",
            details={"payload": payload},
        )
    normalized = continuity_summary.strip()
    forbidden = _FORBIDDEN_MEMORY_TOKEN_RE.search(normalized)
    if forbidden is not None:
        raise HierarchicalStageValidationError(
            "generation_memory continuity_summary must not contain runtime-owned tokens.",
            details={"forbidden_token": forbidden.group(1).lower()},
        )
    return GenerationMemoryRecord(
        reasoning=reasoning.strip(),
        cluster_assessment_summary=cluster_assessment_summary,
        algorithm_assessment_summary=algorithm_assessment_summary,
        parameter_refinement_summary=parameter_refinement_summary,
        continuity_summary=normalized,
    )


def write_generation_memory_payload(
    record: GenerationMemoryRecord,
) -> dict[str, object]:
    """Serialize the persisted generation memory record."""

    payload: dict[str, object] = {
        "reasoning": record.reasoning,
        "cluster_assessment_summary": record.cluster_assessment_summary,
        "algorithm_assessment_summary": record.algorithm_assessment_summary,
        "parameter_refinement_summary": record.parameter_refinement_summary,
        "continuity_summary": record.continuity_summary,
    }
    if record.observed_generation is not None:
        payload["observed_generation"] = record.observed_generation
    if record.generation_best_fitness is not None:
        payload["generation_best_fitness"] = record.generation_best_fitness
    if record.best_so_far_fitness is not None:
        payload["best_so_far_fitness"] = record.best_so_far_fitness
    return payload
