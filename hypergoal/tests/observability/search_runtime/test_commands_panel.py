from __future__ import annotations

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.commands_panel import (
    render_commands_panel,
)


def test_render_commands_panel_includes_model_explorer_cheat_sheet() -> None:
    state = RunViewState(run_id="run", mode="interactive")

    rendered = render_commands_panel(state)

    assert "Ctrl+J explorer list" in rendered
    assert (
        "explorer base | explorer effective | explorer target target=<target>"
        in rendered
    )
    assert (
        "explorer targets generation=current method=boolean min_abs=0.05 limit=20"
        in rendered
    )
    assert (
        "explorer trace target=<target> from=2 to=10 limit=20 | explorer open 1"
        in rendered
    )
    assert "Ctrl+Y graph" in rendered
    assert "graph on|off" in rendered
    assert (
        "explorer graph generation=current mode=overlay metric=empirical svg=on"
        in rendered
    )
