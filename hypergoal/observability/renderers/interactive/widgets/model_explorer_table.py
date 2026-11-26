"""Model explorer table helpers for Textual interactive UI."""

from __future__ import annotations

from textual.widgets import DataTable
from textual.widgets._data_table import RowKey

from hypergoal.observability.renderers.base import RunViewState

MODEL_EXPLORER_VISIBLE_ROWS = 10
_EMPTY_ROW_KEY = "empty"

_MODE_COLUMNS: dict[str, tuple[str, ...]] = {
    "base_current": ("idx", "target", "family", "summary"),
    "effective_current": ("idx", "target", "family", "summary"),
    "list": ("idx", "generation", "updates", "abs_delta", "top_target"),
    "show": ("idx", "target", "abs_delta", "signed", "updates"),
    "contexts": (
        "idx",
        "target",
        "method",
        "abs_delta",
        "signed",
        "updates",
        "seq",
    ),
    "trace": (
        "idx",
        "generation",
        "method",
        "abs_delta",
        "signed",
        "reward",
        "seq",
        "hash",
    ),
    "diff": ("idx", "target", "abs_diff", "signed_diff"),
    "target_detail": (
        "idx",
        "kind",
        "option_idx",
        "label",
        "source",
        "weight",
        "probability",
        "delta_weight",
        "delta_probability",
    ),
    "target_detail_current_plane": (
        "idx",
        "kind",
        "option_idx",
        "label",
        "source",
        "weight",
        "probability",
        "delta_weight",
        "delta_probability",
    ),
}


def configure_model_explorer_table(table: DataTable[str], mode: str) -> None:
    """Configure model explorer columns for the active explorer mode."""

    table.cursor_type = "row"
    table.zebra_stripes = True

    columns = _MODE_COLUMNS.get(mode)
    if columns is None:
        if table.columns:
            table.clear(columns=True)
        return

    table.clear(columns=True)
    table.add_columns(*columns)


def refresh_model_explorer_table(
    table: DataTable[str],
    state: RunViewState,
    *,
    preferred_index: int | None,
) -> int | None:
    """Render explorer rows and keep the cursor near selected row index."""

    mode = state.model_explorer_mode
    rows = state.model_explorer_rows
    configure_model_explorer_table(table, mode)
    table.clear(columns=False)

    if mode == "summary":
        table.add_row("Summary mode has no explorer rows.", key=_EMPTY_ROW_KEY)
        table.move_cursor(row=0, column=0, animate=False)
        return None

    if not rows:
        width = max(1, len(table.columns))
        table.add_row(*(["-"] * width), key=_EMPTY_ROW_KEY)
        table.move_cursor(row=0, column=0, animate=False)
        return None

    for idx, row in enumerate(rows, start=1):
        table.add_row(
            *_row_cells(mode=mode, index=idx, row=row),
            key=f"idx:{idx}",
        )

    selected_index = _normalize_selected_index(
        (
            preferred_index
            if isinstance(preferred_index, int)
            else state.model_explorer_selected_index
        ),
        len(rows),
    )
    if selected_index is None:
        selected_index = 1
    table.move_cursor(row=selected_index - 1, column=0, animate=False)
    return selected_index


def model_row_index_from_row_key(row_key: RowKey | str | None) -> int | None:
    """Return 1-based model explorer row index for a table row key."""

    if row_key is None:
        return None
    raw = row_key.value if isinstance(row_key, RowKey) else str(row_key)
    if not isinstance(raw, str):
        return None
    if not raw.startswith("idx:"):
        return None
    candidate = raw.removeprefix("idx:")
    if not candidate.isdigit():
        return None
    row_index = int(candidate)
    if row_index <= 0:
        return None
    return row_index


def _normalize_selected_index(index: int | None, row_count: int) -> int | None:
    if row_count <= 0:
        return None
    if index is None:
        return 1
    if int(index) <= 0 or int(index) > row_count:
        return None
    return int(index)


def _row_cells(
    *,
    mode: str,
    index: int,
    row: dict[str, object],
) -> tuple[str, ...]:
    if mode in {"base_current", "effective_current"}:
        return (
            str(index),
            str(row.get("target", ""))[:34],
            str(row.get("family", ""))[:14],
            str(row.get("summary", ""))[:48],
        )
    if mode == "list":
        return (
            str(index),
            str(row.get("generation", "?")),
            str(row.get("updates_total", "n/a")),
            _format_float(row.get("abs_delta_total")),
            str(row.get("top_target", ""))[:30],
        )
    if mode == "show":
        return (
            str(index),
            str(row.get("target", ""))[:34],
            _format_float(row.get("abs_delta")),
            _format_float(row.get("signed_delta")),
            str(row.get("updates", "n/a")),
        )
    if mode == "contexts":
        return (
            str(index),
            str(row.get("target", ""))[:34],
            str(row.get("method", ""))[:10],
            _format_float(row.get("abs_delta")),
            _format_float(row.get("signed_delta")),
            str(row.get("updates", "n/a")),
            str(row.get("evaluation_seq", "")),
        )
    if mode == "trace":
        return (
            str(index),
            str(row.get("generation", "")),
            str(row.get("method", ""))[:10],
            _format_float(row.get("abs_delta")),
            _format_float(row.get("signed_delta")),
            _format_float(row.get("reward")),
            str(row.get("evaluation_seq", "")),
            str(row.get("pipeline_hash", ""))[:12],
        )
    if mode == "diff":
        return (
            str(index),
            str(row.get("target", ""))[:34],
            _format_float(row.get("abs_diff")),
            _format_float(row.get("signed_diff")),
        )
    if mode in {"target_detail", "target_detail_current_plane"}:
        kind = str(row.get("kind", ""))
        if kind == "meta":
            target = str(row.get("target", ""))
            family = str(row.get("family", ""))
            n_options = str(row.get("n_options", ""))
            generation = str(row.get("generation", ""))
            plane = str(row.get("plane", ""))
            plane_text = "" if not plane else f" plane={plane}"
            return (
                str(index),
                "meta",
                "-",
                (
                    f"target={target} family={family} n={n_options} "
                    f"gen={generation}{plane_text}"
                )[:48],
                "-",
                "-",
                "-",
                "-",
                "-",
            )
        if kind == "info":
            return (
                str(index),
                "info",
                "-",
                str(row.get("message", ""))[:48],
                "-",
                "-",
                "-",
                "-",
                "-",
            )
        return (
            str(index),
            "option",
            str(row.get("option_idx", "")),
            str(row.get("label", ""))[:48],
            str(row.get("label_source", "")),
            _format_float(row.get("weight")),
            _format_float(row.get("probability")),
            _format_float(row.get("delta_weight")),
            _format_float(row.get("delta_probability")),
        )
    return (str(index), str(row))


def _format_float(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.6f}"
    return "n/a"
