"""Textual app for interactive search runtime rendering and command ingress."""

from __future__ import annotations

from threading import Event
from typing import Callable

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.widgets import Button, DataTable, Footer, Header, Input, Static, Tree

from hypergoal.observability.renderers.interactive.command_history import CommandHistory
from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets import (
    MODEL_EXPLORER_VISIBLE_ROWS,
    PIPELINES_VISIBLE_ROWS,
    build_inspect_tree,
    configure_model_explorer_table,
    configure_pipelines_table,
    inspect_content_key,
    inspect_header_label,
    model_row_index_from_row_key,
    pipeline_seq_from_row_key,
    refresh_model_explorer_table,
    refresh_pipelines_table,
    render_commands_panel,
    render_errors_panel,
    render_model_explorer_meta_panel,
    render_model_graph_panel,
    render_model_summary_panel,
    render_status_panel,
    render_top_panel,
)

CommandPublisher = Callable[[str], None]
_PIPELINES_TABLE_HEIGHT = PIPELINES_VISIBLE_ROWS + 2
_MODEL_TABLE_HEIGHT = MODEL_EXPLORER_VISIBLE_ROWS + 2
_MODEL_GRAPH_PANEL_HEIGHT = 18


class TextualRuntimeApp(App[None]):
    """Terminal UI for interactive search status and commands."""

    CSS = """
    Screen {
        layout: vertical;
    }
    #status {
        height: auto;
        min-height: 10;
        border: solid $accent;
        padding: 0 1;
    }
    #pipelines {
        height: %d;
        min-height: %d;
        border: solid $primary;
    }
    #model_explorer {
        height: %d;
        min-height: %d;
        border: solid $primary;
    }
    #model_graph {
        height: %d;
        min-height: %d;
        border: solid $primary;
        padding: 0 1;
    }
    #explorer_actions {
        height: auto;
    }
    #explorer_actions > Button {
        width: 1fr;
    }
    #inspect, #top, #errors, #model_meta, #commands {
        height: auto;
        border: solid $primary;
        padding: 0 1;
    }
    #command_input {
        dock: bottom;
    }
    """ % (
        _PIPELINES_TABLE_HEIGHT,
        _PIPELINES_TABLE_HEIGHT,
        _MODEL_TABLE_HEIGHT,
        _MODEL_TABLE_HEIGHT,
        _MODEL_GRAPH_PANEL_HEIGHT,
        _MODEL_GRAPH_PANEL_HEIGHT,
    )
    BINDINGS = [
        Binding("ctrl+c", "interrupt", "Interrupt"),
        Binding("ctrl+p", "toggle_pipelines", "Pipelines"),
        Binding("ctrl+t", "toggle_top", "Top"),
        Binding("ctrl+e", "toggle_errors", "Errors"),
        Binding("ctrl+m", "toggle_model", "Model"),
        Binding("ctrl+y", "toggle_graph", "Graph"),
        Binding("ctrl+j", "model_explorer", "Model Explorer"),
        Binding("ctrl+b", "model_back", "Explorer Back"),
        Binding("ctrl+d", "model_detail_toggle", "Explorer Detail"),
        Binding("ctrl+g", "focus_model", "Model Table"),
        Binding("ctrl+k", "focus_graph", "Graph Panel"),
        Binding("ctrl+i", "focus_inspect", "Inspect"),
        Binding("ctrl+h", "show_help", "Help"),
        Binding("up", "history_prev", "History Prev"),
        Binding("down", "history_next", "History Next"),
    ]

    def __init__(
        self,
        *,
        initial_state: RunViewState,
        ready_event: Event,
        command_publisher: CommandPublisher | None,
    ) -> None:
        super().__init__()
        self._state = initial_state
        self._ready_event = ready_event
        self._command_publisher = command_publisher
        self._interrupt_requested = False
        self._history = CommandHistory()
        self._mounted = False
        self._inspect_key: tuple[object, ...] | None = None
        self._updating_pipelines = False
        self._preferred_pipeline_seq: int | None = None
        self._rendered_pipeline_activity_version: int | None = None
        self._rendered_pipeline_focus_seq: int | None = None
        self._updating_model_explorer = False
        self._preferred_model_row_index: int | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static(id="status", markup=False)
        yield DataTable(id="pipelines")
        yield Tree("Inspect: none (run `inspect <selector>`).", id="inspect")
        yield Static(id="top", markup=False)
        yield Static(id="errors", markup=False)
        yield Static(id="model_meta", markup=False)
        yield Horizontal(
            Button("Explorer Base", id="explorer_base"),
            Button("Explorer Effective", id="explorer_effective"),
            Button("Explorer List", id="explorer_list"),
            id="explorer_actions",
        )
        yield DataTable(id="model_explorer")
        yield Static(id="model_graph", markup=False)
        yield Static(id="commands", markup=False)
        yield Input(
            placeholder="Type command: help | inspect <selector>|clear | explorer list | stop",
            id="command_input",
        )
        yield Footer()

    def on_mount(self) -> None:
        configure_pipelines_table(self.query_one("#pipelines", DataTable))
        configure_model_explorer_table(
            self.query_one("#model_explorer", DataTable),
            self._state.model_explorer_mode,
        )
        self._mounted = True
        self._render(self._state)
        self._focus_input()
        self._ready_event.set()

    def on_unmount(self) -> None:
        self._mounted = False

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._submit_command(event.value)
        event.input.value = ""
        self._focus_input()

    def action_interrupt(self) -> None:
        if not self._interrupt_requested:
            self._interrupt_requested = True
            self._submit_command("stop")
            return
        self.exit()

    def action_show_help(self) -> None:
        self._submit_command("help")

    def action_toggle_pipelines(self) -> None:
        enabled = not self._state.show_pipelines
        self._submit_command(f"pipelines {'on' if enabled else 'off'}")

    def action_toggle_top(self) -> None:
        enabled = not self._state.show_leaderboard
        self._submit_command(f"top {'on' if enabled else 'off'}")

    def action_toggle_errors(self) -> None:
        enabled = not self._state.show_errors
        self._submit_command(f"errors {'on' if enabled else 'off'}")

    def action_toggle_model(self) -> None:
        enabled = not self._state.show_model
        self._submit_command(f"model {'on' if enabled else 'off'}")

    def action_toggle_graph(self) -> None:
        enabled = not self._state.show_graph
        self._submit_command(f"graph {'on' if enabled else 'off'}")

    def action_model_explorer(self) -> None:
        self._submit_command("explorer list")

    def action_model_back(self) -> None:
        self._submit_command("explorer back")

    def action_model_detail_toggle(self) -> None:
        enabled = not self._state.model_explorer_detail_enabled
        self._submit_command(f"explorer detail {'on' if enabled else 'off'}")

    def action_focus_inspect(self) -> None:
        self.query_one("#inspect", Tree).focus()

    def action_focus_model(self) -> None:
        self.query_one("#model_explorer", DataTable).focus()

    def action_focus_graph(self) -> None:
        self.query_one("#model_graph", Static).focus()

    def action_history_prev(self) -> None:
        input_widget = self.query_one("#command_input", Input)
        input_widget.value = self._history.previous(input_widget.value)

    def action_history_next(self) -> None:
        input_widget = self.query_one("#command_input", Input)
        input_widget.value = self._history.next(input_widget.value)

    def set_command_publisher(self, publisher: CommandPublisher | None) -> None:
        """Update runtime command publisher callback."""

        self._command_publisher = publisher

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "pipelines":
            if self._updating_pipelines:
                return
            seq = pipeline_seq_from_row_key(event.row_key)
            if seq is None:
                return
            self._preferred_pipeline_seq = int(seq)
            self._submit_command(f"inspect seq:{seq}")
            self._focus_input()
            return
        if event.data_table.id == "model_explorer":
            if self._updating_model_explorer:
                return
            row_index = model_row_index_from_row_key(event.row_key)
            if row_index is None:
                return
            self._preferred_model_row_index = int(row_index)
            self._submit_command(f"explorer open {row_index}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "explorer_base":
            self._submit_command("explorer base")
            self._focus_input()
            return
        if button_id == "explorer_effective":
            self._submit_command("explorer effective")
            self._focus_input()
            return
        if button_id == "explorer_list":
            self._submit_command("explorer list")
            self._focus_input()

    def on_data_table_cell_selected(self, event: DataTable.CellSelected) -> None:
        row_index = int(event.coordinate.row)
        row_keys = list(event.data_table.ordered_rows)
        if row_index < 0 or row_index >= len(row_keys):
            return
        if event.data_table.id == "pipelines":
            if self._updating_pipelines:
                return
            seq = pipeline_seq_from_row_key(row_keys[row_index])
            if seq is None:
                return
            self._preferred_pipeline_seq = int(seq)
            self._submit_command(f"inspect seq:{seq}")
            self._focus_input()
            return
        if event.data_table.id == "model_explorer":
            if self._updating_model_explorer:
                return
            selected_index = model_row_index_from_row_key(row_keys[row_index])
            if selected_index is None:
                return
            self._preferred_model_row_index = int(selected_index)
            self._submit_command(f"explorer select {selected_index}")

    def update_state(self, state: RunViewState) -> None:
        """Apply a new reduced state snapshot and refresh all visible panels."""

        self._state = state
        if not self._mounted:
            return
        try:
            self._render(state)
        except NoMatches:
            # UI may already be torn down (for example during app exit); ignore
            # late updates from background runtime threads.
            self._mounted = False

    def _submit_command(self, raw_command: str) -> None:
        command = raw_command.strip()
        if not command:
            return
        self._history.record(command)
        publisher = self._command_publisher
        if publisher is not None:
            publisher(command)

    def _render(self, state: RunViewState) -> None:
        self.query_one("#status", Static).update(render_status_panel(state))
        pipelines_table = self.query_one("#pipelines", DataTable)
        pipelines_table.display = bool(state.show_pipelines)
        if state.show_pipelines:
            self._updating_pipelines = True
            try:
                preferred_seq = (
                    int(state.inspect_focus_seq)
                    if state.inspect_focus_seq is not None
                    else self._preferred_pipeline_seq
                )
                should_refresh = (
                    self._rendered_pipeline_activity_version
                    != int(state.pipeline_activity_version)
                    or self._rendered_pipeline_focus_seq != preferred_seq
                )
                if should_refresh:
                    self._preferred_pipeline_seq = refresh_pipelines_table(
                        pipelines_table,
                        state,
                        preferred_seq=preferred_seq,
                    )
                    self._rendered_pipeline_activity_version = int(
                        state.pipeline_activity_version
                    )
                    self._rendered_pipeline_focus_seq = self._preferred_pipeline_seq
            finally:
                self._updating_pipelines = False
        self.query_one("#top", Static).update(
            render_top_panel(state)
            if state.show_leaderboard
            else "Top candidates panel hidden. Use `top on`."
        )
        self.query_one("#errors", Static).update(
            render_errors_panel(state)
            if state.show_errors
            else "Errors panel hidden. Use `errors on`."
        )
        model_meta = self.query_one("#model_meta", Static)
        explorer_actions = self.query_one("#explorer_actions", Horizontal)
        model_table = self.query_one("#model_explorer", DataTable)
        model_graph = self.query_one("#model_graph", Static)
        explorer_actions.display = bool(state.show_model)
        if not state.show_model:
            model_meta.update("Model panel hidden. Use `model on`.")
            model_table.display = False
        elif state.model_explorer_mode == "summary":
            model_meta.update(render_model_summary_panel(state))
            model_table.display = False
        else:
            model_meta.update(render_model_explorer_meta_panel(state))
            model_table.display = True
            self._updating_model_explorer = True
            try:
                preferred_row_index = (
                    int(state.model_explorer_selected_index)
                    if state.model_explorer_selected_index is not None
                    else self._preferred_model_row_index
                )
                self._preferred_model_row_index = refresh_model_explorer_table(
                    model_table,
                    state,
                    preferred_index=preferred_row_index,
                )
            finally:
                self._updating_model_explorer = False

        model_graph.display = bool(state.show_graph)
        if state.show_graph:
            model_graph.update(render_model_graph_panel(state))
        inspect_tree = self.query_one("#inspect", Tree)
        inspect_tree.root.set_label(inspect_header_label(state))
        next_inspect_key = inspect_content_key(state)
        if next_inspect_key != self._inspect_key:
            build_inspect_tree(inspect_tree, state)
            self._inspect_key = next_inspect_key
        self.query_one("#commands", Static).update(render_commands_panel(state))

    def _focus_input(self) -> None:
        try:
            input_widget = self.query_one("#command_input", Input)
        except NoMatches:
            self._mounted = False
            return
        if not input_widget.has_focus:
            input_widget.focus()
