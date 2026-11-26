"""Search budget rendering for hyperprior prompts.

Assembles a compact text block describing the configured search budget so that
LLM-based hyperprior advisors are budget-aware: they see generations completed
of the configured generations cap, wall-clock elapsed since the first hyperprior
call, and the wall-clock cap (when configured) as a parenthetical suffix.

The block is intentionally policy-free: it exposes the two bounds operationally
used on this project (`max_generations`, always set; `search_timeout_s`,
optional) and lets the LLM derive policy. Other stop conditions enforced by PGE
remain unchanged and are not surfaced here.

Mirrors the style of `compute_environment.py`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchBudgetSnapshot:
    """Snapshot of the configured search budget and current consumption.

    Attributes:
        max_generations: Total generations budget (runtime default 100).
            ``None`` is tolerated for fixtures only and renders as ``unbounded``;
            production always supplies a concrete integer.
        completed_generations: Generations completed so far. Equals
            ``SearchState.current_generation_number``.
        search_timeout_s: Run-level wall-clock cap in seconds, or ``None`` when
            no wall-clock cap is configured.
        elapsed_s: Wall-clock seconds since the first ``propose()`` call, or
            ``None`` on the very first call (before any elapsed time is
            measurable).
    """

    max_generations: int | None
    completed_generations: int
    search_timeout_s: float | None
    elapsed_s: float | None


def render_search_budget_text(snapshot: SearchBudgetSnapshot) -> str:
    """Render a compact two-line plain-text block for prompt injection.

    The output always contains exactly two lines, regardless of which bounds
    are configured:

    - ``- Generations: {completed} of {max_generations} completed`` (where
      ``max_generations`` renders as ``unbounded`` when ``None``).
    - ``- Wall-clock: {elapsed_min:.1f} min elapsed`` with
      ``(of {budget_min:.1f} min budget)`` appended when ``search_timeout_s``
      is set. ``elapsed_min`` is ``0.0`` when ``elapsed_s`` is ``None``.
    """
    max_gens_part = (
        "unbounded"
        if snapshot.max_generations is None
        else str(snapshot.max_generations)
    )
    generations_line = (
        f"- Generations: {snapshot.completed_generations} of {max_gens_part} completed"
    )

    elapsed_min = snapshot.elapsed_s / 60.0 if snapshot.elapsed_s is not None else 0.0
    wall_clock_line = f"- Wall-clock: {elapsed_min:.1f} min elapsed"
    if snapshot.search_timeout_s is not None:
        budget_min = snapshot.search_timeout_s / 60.0
        wall_clock_line += f" (of {budget_min:.1f} min budget)"

    return "\n".join([generations_line, wall_clock_line])
