"""Top-candidates panel renderer for Textual interactive UI."""

from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState


def render_top_panel(state: RunViewState) -> str:
    """Render top-candidate leaderboard panel."""

    if not state.top_candidates:
        return "No successful candidates yet."

    lines = ["rank  hash          gen  score"]
    for index, candidate in enumerate(state.top_candidates[:5], start=1):
        score = _primary_score(candidate.metrics)
        marker = ""
        if (
            state.inspect_focus_hash is not None
            and candidate.pipeline_hash == state.inspect_focus_hash
        ):
            marker = "*"
        lines.append(
            f"{str(index) + marker:<4}  {candidate.pipeline_hash[:12]:<12}  "
            f"{candidate.generation:>3}  "
            f"{'n/a' if score is None else f'{score:.6f}':>9}"
        )
    return "\n".join(lines)


def _primary_score(metrics: dict[str, float]) -> float | None:
    for _, value in metrics.items():
        return float(value)
    return None
