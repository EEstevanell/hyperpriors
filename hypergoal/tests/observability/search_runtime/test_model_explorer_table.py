from __future__ import annotations

from textual.widgets._data_table import RowKey

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.model_explorer_table import (
    model_row_index_from_row_key,
    refresh_model_explorer_table,
)


class _StubTable:
    def __init__(self) -> None:
        self.cursor_type = "cell"
        self.zebra_stripes = False
        self.columns: list[str] = []
        self.rows: list[tuple[str, ...]] = []
        self.display = True
        self.moved_row: int | None = None

    def clear(self, *, columns: bool = False) -> None:
        self.rows = []
        if columns:
            self.columns = []

    def add_columns(self, *columns: str) -> None:
        self.columns.extend(columns)

    def add_row(self, *values: str, key: str | None = None) -> None:
        _ = key
        self.rows.append(tuple(values))

    def move_cursor(self, *, row: int, column: int, animate: bool) -> None:
        _ = column, animate
        self.moved_row = int(row)


def test_refresh_model_explorer_table_renders_trace_rows() -> None:
    table = _StubTable()
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_explorer_mode="trace",
        model_explorer_rows=[
            {
                "generation": 1,
                "method": "boolean",
                "abs_delta": 0.4,
                "signed_delta": 0.1,
                "reward": 1.0,
                "evaluation_seq": 5,
                "pipeline_hash": "hash-1",
            }
        ],
        model_explorer_selected_index=1,
    )

    selected_index = refresh_model_explorer_table(
        table,
        state,
        preferred_index=state.model_explorer_selected_index,
    )

    assert selected_index == 1
    assert len(table.columns) == 8
    assert len(table.rows) == 1
    assert table.moved_row == 0


def test_model_row_index_from_row_key_parses_expected_format() -> None:
    assert model_row_index_from_row_key(RowKey("idx:3")) == 3
    assert model_row_index_from_row_key("idx:7") == 7
    assert model_row_index_from_row_key("seq:7") is None


def test_refresh_model_explorer_table_renders_target_detail_rows() -> None:
    table = _StubTable()
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_explorer_mode="target_detail",
        model_explorer_rows=[
            {
                "kind": "meta",
                "target": "Algorithm_optimizer",
                "family": "categorical",
                "n_options": 2,
                "generation": 1,
            },
            {
                "kind": "option",
                "option_idx": 0,
                "label": "idx:0",
                "label_source": "unknown",
                "weight": 1.0,
                "probability": 0.4,
                "delta_weight": 0.1,
                "delta_probability": 0.05,
            },
        ],
        model_explorer_selected_index=2,
    )

    selected_index = refresh_model_explorer_table(
        table,
        state,
        preferred_index=state.model_explorer_selected_index,
    )

    assert selected_index == 2
    assert len(table.columns) == 9
    assert len(table.rows) == 2
    assert table.rows[0][1] == "meta"
    assert table.rows[1][1] == "option"
    assert table.rows[1][3] == "idx:0"


def test_refresh_model_explorer_table_renders_base_current_rows() -> None:
    table = _StubTable()
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_explorer_mode="base_current",
        model_explorer_rows=[
            {
                "target": "Algorithm_optimizer",
                "family": "categorical",
                "summary": "n_options=3",
            }
        ],
        model_explorer_selected_index=1,
    )

    selected_index = refresh_model_explorer_table(
        table,
        state,
        preferred_index=state.model_explorer_selected_index,
    )

    assert selected_index == 1
    assert len(table.columns) == 4
    assert table.columns == ["idx", "target", "family", "summary"]
    assert table.rows[0][1] == "Algorithm_optimizer"
    assert table.rows[0][2] == "categorical"


def test_refresh_model_explorer_table_renders_target_detail_current_plane_rows() -> (
    None
):
    table = _StubTable()
    state = RunViewState(
        run_id="run",
        mode="interactive",
        model_explorer_mode="target_detail_current_plane",
        model_explorer_rows=[
            {
                "kind": "meta",
                "target": "Algorithm_optimizer",
                "family": "categorical",
                "n_options": 2,
                "generation": 0,
                "plane": "base",
            },
            {
                "kind": "option",
                "option_idx": 0,
                "label": "idx:0",
                "label_source": "unknown",
                "weight": 1.0,
                "probability": 0.5,
            },
        ],
        model_explorer_selected_index=1,
    )

    selected_index = refresh_model_explorer_table(
        table,
        state,
        preferred_index=state.model_explorer_selected_index,
    )

    assert selected_index == 1
    assert len(table.columns) == 9
    assert table.rows[0][1] == "meta"
    assert table.rows[1][1] == "option"
