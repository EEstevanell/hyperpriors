from __future__ import annotations

from dataclasses import dataclass, field

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.inspect_panel import (
    inspect_header_label,
)
from hypergoal.observability.renderers.interactive.widgets.pipelines_panel import (
    configure_pipelines_table,
    refresh_pipelines_table,
)
from hypergoal.observability.search_runtime.state_models import PipelineActivityRow


@dataclass(slots=True)
class _StubTable:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[str, ...]] = field(default_factory=list)
    cursor_type: str | None = None
    zebra_stripes: bool = False
    cursor_row: int | None = None
    cursor_column: int | None = None

    def add_columns(self, *columns: str) -> None:
        self.columns.extend(str(col) for col in columns)

    def clear(self, *, columns: bool) -> None:
        _ = columns
        self.rows.clear()

    def add_row(self, *cells: str, key: str | None = None) -> None:
        _ = key
        self.rows.append(tuple(str(cell) for cell in cells))

    def move_cursor(self, *, row: int, column: int, animate: bool) -> None:
        _ = animate
        self.cursor_row = int(row)
        self.cursor_column = int(column)


def test_pipelines_panel_renders_source_and_sample_sequence() -> None:
    table = _StubTable()
    state = RunViewState(
        run_id="run",
        mode="interactive",
        pipeline_activity=[
            PipelineActivityRow(
                evaluation_seq=6,
                sample_seq=11,
                generation=0,
                pipeline_hash="hash-123456",
                source="base",
                status="SUCCESS",
                primary_score=0.8,
                short_repr="LowerPriority()",
                repr_missing=False,
                repr_missing_reason="",
            ),
            PipelineActivityRow(
                evaluation_seq=7,
                sample_seq=12,
                generation=0,
                pipeline_hash="hash-abcdef",
                source="effective",
                status="STARTED",
                primary_score=0.9,
                short_repr="Identity()",
                repr_missing=False,
                repr_missing_reason="",
            ),
        ],
    )

    configure_pipelines_table(table)
    selected = refresh_pipelines_table(table, state, preferred_seq=None)

    assert table.columns == [
        "seq",
        "sample",
        "source",
        "gen",
        "hash",
        "status",
        "score",
        "repr",
    ]
    assert selected == 7
    assert table.rows
    first = table.rows[0]
    second = table.rows[1]
    assert first[0] == "7"
    assert first[1] == "12"
    assert first[2] == "effective"
    assert first[3] == "0"
    assert first[4] == "hash-abcdef"[:12]
    assert second[0] == "6"


def test_inspect_header_includes_source_provenance() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        inspect_selector="seq:7",
        inspect_focus_seq=7,
        pipeline_activity=[
            PipelineActivityRow(
                evaluation_seq=7,
                sample_seq=12,
                generation=0,
                pipeline_hash="hash-abcdef",
                source="effective",
                status="SUCCESS",
                primary_score=0.9,
                short_repr="Identity()",
                repr_missing=False,
                repr_missing_reason="",
            )
        ],
    )

    label = inspect_header_label(state)
    assert "source=effective" in label
    assert "sample=12" in label
