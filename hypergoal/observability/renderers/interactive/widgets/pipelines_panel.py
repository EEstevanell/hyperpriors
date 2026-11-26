"""Pipeline activity panel helpers for Textual interactive UI."""

from __future__ import annotations

from textual.widgets import DataTable
from textual.widgets._data_table import RowKey

from hypergoal.observability.renderers.base import RunViewState

PIPELINES_VISIBLE_ROWS = 10
_PIPELINE_RENDER_MAX = 200
_EMPTY_ROW_KEY = "empty"


def configure_pipelines_table(table: DataTable[str]) -> None:
    """Configure columns and interaction policy for the pipelines table."""

    table.cursor_type = "row"
    table.zebra_stripes = True
    if table.columns:
        return

    table.add_columns(
        "seq",
        "sample",
        "source",
        "gen",
        "hash",
        "status",
        "score",
        "repr",
    )


def refresh_pipelines_table(
    table: DataTable[str],
    state: RunViewState,
    *,
    preferred_seq: int | None,
) -> int | None:
    """Re-render pipelines rows and keep cursor near the preferred sequence."""

    configure_pipelines_table(table)
    table.clear(columns=False)

    if not state.pipeline_activity:
        table.add_row(
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "No activity yet.",
            key=_EMPTY_ROW_KEY,
        )
        table.move_cursor(row=0, column=0, animate=False)
        return None

    rows = list(reversed(state.pipeline_activity[-_PIPELINE_RENDER_MAX:]))
    selected_index: int | None = None
    for idx, row in enumerate(rows):
        score = (
            "n/a" if row.primary_score is None else f"{float(row.primary_score):.6f}"
        )
        short_repr = (
            row.short_repr
            if row.short_repr is not None
            else ("<repr missing>" if row.repr_missing else "")
        )
        table.add_row(
            str(int(row.evaluation_seq)),
            "?" if row.sample_seq is None else str(int(row.sample_seq)),
            str(row.source or "?"),
            "?" if row.generation is None else str(int(row.generation)),
            (row.pipeline_hash or "?")[:12],
            str(row.status),
            score,
            short_repr[:80],
            key=f"seq:{int(row.evaluation_seq)}",
        )
        if preferred_seq is not None and int(row.evaluation_seq) == int(preferred_seq):
            selected_index = idx

    if selected_index is None:
        selected_index = 0

    table.move_cursor(row=selected_index, column=0, animate=False)
    return int(rows[selected_index].evaluation_seq)


def pipeline_seq_from_row_key(row_key: RowKey | str | None) -> int | None:
    """Return evaluation sequence for a table row key, if available."""

    if row_key is None:
        return None

    raw = row_key.value if isinstance(row_key, RowKey) else str(row_key)
    if not isinstance(raw, str):
        return None
    if not raw.startswith("seq:"):
        return None
    candidate = raw.removeprefix("seq:")
    if not candidate.isdigit():
        return None
    return int(candidate)
