"""Schema loading and strict JSON Schema validation helpers."""

from __future__ import annotations

from collections.abc import Sequence
import importlib
import json
from pathlib import Path
from typing import cast

from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
    HyperpriorsSchemaValidationError,
)

_SCHEMAS_DIR = Path(__file__).resolve().parents[1] / "schemas"
_MAX_VALIDATION_ERRORS = 8


def load_schema(schema_filename: str) -> dict[str, object]:
    """Load one schema from the pinned hyperpriors schema directory."""

    candidate = (_SCHEMAS_DIR / schema_filename).resolve()
    if not candidate.is_relative_to(_SCHEMAS_DIR):
        raise HyperpriorsConfigError(
            "Schema path escapes hyperpriors schema directory.",
            details={"schema_filename": schema_filename},
        )
    if not candidate.exists():
        raise HyperpriorsConfigError(
            "Requested schema file does not exist.",
            details={"schema_filename": schema_filename},
        )
    try:
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HyperpriorsConfigError(
            "Schema file is not valid JSON.",
            details={"schema_filename": schema_filename},
        ) from exc
    if not isinstance(loaded, dict):
        raise HyperpriorsConfigError(
            "Schema file must contain a JSON object.",
            details={"schema_filename": schema_filename},
        )
    return cast(dict[str, object], loaded)


def validate_payload_against_schema(
    *,
    payload: dict[str, object],
    schema: dict[str, object],
    diagnostics_limit: int = _MAX_VALIDATION_ERRORS,
) -> None:
    """Validate one payload against one JSON Schema using strict diagnostics."""

    jsonschema = _import_jsonschema()
    Draft202012Validator = getattr(jsonschema, "Draft202012Validator")
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    if not errors:
        return

    diagnostics: list[dict[str, object]] = []
    for err in errors[:diagnostics_limit]:
        diagnostics.append(
            {
                "message": err.message,
                "json_path": _json_path(err.path),
                "schema_path": _json_path(err.schema_path),
            }
        )
    raise HyperpriorsSchemaValidationError(
        "Structured output failed schema validation.",
        details={
            "validation_errors": diagnostics,
            "validation_error_count": len(errors),
            "validation_error_limit": diagnostics_limit,
        },
    )


def _import_jsonschema() -> object:
    try:
        return importlib.import_module("jsonschema")
    except ImportError as exc:
        raise HyperpriorsConfigError(
            "JSON Schema validation requires optional dependency `jsonschema`. "
            "Install with `pip install 'hypergoal[llm]'`.",
        ) from exc


def _json_path(path_items: Sequence[object]) -> str:
    if len(path_items) == 0:
        return "$"
    return "$." + ".".join(str(item) for item in path_items)
