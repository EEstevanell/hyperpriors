"""Command feedback panel renderer for Textual interactive UI."""

from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState


def render_commands_panel(state: RunViewState) -> str:
    """Render command feedback and keyboard hints."""

    lines = [
        state.command_feedback,
        "",
        (
            "Keys: Ctrl+C stop/exit | Ctrl+P pipelines | Ctrl+T top | Ctrl+E errors | "
            "Ctrl+M model | Ctrl+Y graph | Ctrl+J explorer list | Ctrl+B explorer back | "
            "Ctrl+D explorer detail | Ctrl+G model table | Ctrl+K graph panel | Ctrl+I inspect"
        ),
        "Graph panel: graph on|off",
        (
            "Model explorer: explorer base|effective|list|show|targets|target|"
            "trace|diff|graph|select|open|detail|back"
        ),
        "Examples: explorer base | explorer effective | explorer target target=<target>",
        "Examples: explorer targets generation=current method=boolean min_abs=0.05 limit=20",
        (
            "Examples: explorer graph generation=current mode=overlay "
            "metric=empirical svg=on"
        ),
        "Examples: explorer trace target=<target> from=2 to=10 limit=20 | explorer open 1",
        "Pipelines table: Up/Down scroll | Enter or click inspect selected seq",
        "Model table: Up/Down scroll | Enter/click open selected row",
        "Quick actions: click Explorer Base / Explorer Effective buttons",
        "Inspect tree: Enter/Right expand | Left collapse | Up/Down move",
    ]
    return "\n".join(lines)
