"""Error panel renderer for Textual interactive UI."""

from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState


def render_errors_panel(state: RunViewState) -> str:
    """Render summarized error buckets and latest error preview."""

    lines = ["category          count"]
    if not state.error_buckets:
        lines.append("SUCCESS              0")
    else:
        for key, value in sorted(state.error_buckets.items(), key=lambda item: item[0]):
            lines.append(f"{key[:16]:<16}  {value:>5}")

    if state.latest_error:
        lines.append("")
        lines.append(f"latest: {state.latest_error[:180]}")
    return "\n".join(lines)
