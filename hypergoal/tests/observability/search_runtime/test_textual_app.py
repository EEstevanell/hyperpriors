from __future__ import annotations

from threading import Event
from types import SimpleNamespace

from textual.css.query import NoMatches
from textual.widgets import DataTable, Static, Tree
from textual.widgets._data_table import RowKey

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.textual_app import TextualRuntimeApp


def test_textual_runtime_app_disables_markup_for_plain_panels() -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )
    widgets = list(app.compose())
    static_by_id = {
        widget.id: widget for widget in widgets if isinstance(widget, Static)
    }

    for panel_id in (
        "status",
        "top",
        "errors",
        "model_meta",
        "model_graph",
        "commands",
    ):
        widget = static_by_id[panel_id]
        assert getattr(widget, "_render_markup") is False

    table_by_id = {
        widget.id: widget for widget in widgets if isinstance(widget, DataTable)
    }
    assert "pipelines" in table_by_id
    assert "model_explorer" in table_by_id

    tree_by_id = {widget.id: widget for widget in widgets if isinstance(widget, Tree)}
    assert "inspect" in tree_by_id


def test_textual_runtime_app_row_selection_submits_inspect_command(monkeypatch) -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )
    table = DataTable(id="pipelines")

    issued: list[str] = []
    monkeypatch.setattr(app, "_submit_command", lambda command: issued.append(command))
    monkeypatch.setattr(app, "_focus_input", lambda: None)

    event = DataTable.RowSelected(table, cursor_row=0, row_key=RowKey("seq:12"))
    app.on_data_table_row_selected(event)

    assert issued == ["inspect seq:12"]


def test_textual_runtime_app_model_explorer_interactions_submit_commands(
    monkeypatch,
) -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )
    table = SimpleNamespace(id="model_explorer", ordered_rows=[RowKey("idx:1")])

    issued: list[str] = []
    monkeypatch.setattr(app, "_submit_command", lambda command: issued.append(command))
    row_event = SimpleNamespace(data_table=table, row_key=RowKey("idx:1"))
    app.on_data_table_row_selected(row_event)

    cell_event = SimpleNamespace(
        data_table=table,
        coordinate=SimpleNamespace(row=0),
    )
    app.on_data_table_cell_selected(cell_event)

    assert issued == ["explorer open 1", "explorer select 1"]


def test_textual_runtime_app_explorer_buttons_submit_commands(monkeypatch) -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )

    issued: list[str] = []
    monkeypatch.setattr(app, "_submit_command", lambda command: issued.append(command))
    monkeypatch.setattr(app, "_focus_input", lambda: None)

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="explorer_base")))
    app.on_button_pressed(
        SimpleNamespace(button=SimpleNamespace(id="explorer_effective"))
    )
    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="explorer_list")))

    assert issued == ["explorer base", "explorer effective", "explorer list"]


def test_textual_runtime_app_skips_pipeline_refresh_when_version_unchanged(
    monkeypatch,
) -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )

    class _StubStatic:
        def __init__(self) -> None:
            self.display = True
            self.value: str | None = None

        def update(self, value: str) -> None:
            self.value = value

    class _StubTable:
        def __init__(self, table_id: str) -> None:
            self.display = True
            self.id = table_id

    class _Root:
        def __init__(self) -> None:
            self.label = ""

        def set_label(self, label: str) -> None:
            self.label = label

    class _StubTree:
        def __init__(self) -> None:
            self.root = _Root()

    widgets = {
        "#status": _StubStatic(),
        "#pipelines": _StubTable("pipelines"),
        "#top": _StubStatic(),
        "#errors": _StubStatic(),
        "#model_meta": _StubStatic(),
        "#explorer_actions": _StubStatic(),
        "#model_graph": _StubStatic(),
        "#model_explorer": _StubTable("model_explorer"),
        "#inspect": _StubTree(),
        "#commands": _StubStatic(),
    }

    monkeypatch.setattr(app, "query_one", lambda selector, _: widgets[selector])
    monkeypatch.setattr(
        "hypergoal.observability.renderers.interactive.textual_app.build_inspect_tree",
        lambda *_args, **_kwargs: None,
    )

    refresh_calls = {"count": 0}

    def _refresh(_table, _state, *, preferred_seq):
        refresh_calls["count"] += 1
        return preferred_seq

    monkeypatch.setattr(
        "hypergoal.observability.renderers.interactive.textual_app.refresh_pipelines_table",
        _refresh,
    )

    state1 = RunViewState(
        run_id="run",
        mode="interactive",
        show_pipelines=True,
        pipeline_activity_version=1,
    )
    state2 = RunViewState(
        run_id="run",
        mode="interactive",
        show_pipelines=True,
        pipeline_activity_version=1,
    )
    state3 = RunViewState(
        run_id="run",
        mode="interactive",
        show_pipelines=True,
        pipeline_activity_version=2,
    )

    app._mounted = True
    app._render(state1)
    app._render(state2)
    app._render(state3)

    assert refresh_calls["count"] == 2


def test_textual_runtime_app_update_state_handles_missing_nodes(
    monkeypatch,
) -> None:
    app = TextualRuntimeApp(
        initial_state=RunViewState(run_id="run", mode="interactive"),
        ready_event=Event(),
        command_publisher=None,
    )
    app._mounted = True

    def _raise_no_matches(_selector: str, _widget_type: object) -> object:
        raise NoMatches("#status")

    monkeypatch.setattr(app, "query_one", _raise_no_matches)

    app.update_state(RunViewState(run_id="run", mode="interactive"))

    assert app._mounted is False
