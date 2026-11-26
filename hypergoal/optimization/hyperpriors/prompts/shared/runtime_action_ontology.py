"""Validated shared runtime action ontology for Hyperpriors prompt layers."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.prompts.types import (
    HyperpriorsPromptManifestError,
)

_ONTOLOGY_DIR = Path(__file__).resolve().parent
_ONTOLOGY_FILE = _ONTOLOGY_DIR / "runtime_action_ontology.json"
_SCHEMA_FILE = _ONTOLOGY_DIR / "runtime_action_ontology.schema.json"


@lru_cache(maxsize=1)
def load_runtime_action_ontology() -> dict[str, object]:
    """Load the validated shared runtime action ontology."""

    schema = _load_json(path=_SCHEMA_FILE)
    payload = _load_json(path=_ONTOLOGY_FILE)
    validate_payload_against_schema(payload=payload, schema=schema)
    return payload


def _load_json(*, path: Path) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HyperpriorsPromptManifestError(
            "Hyperpriors runtime action ontology file must be valid JSON.",
            details={"path": str(path), "line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(parsed, dict):
        raise HyperpriorsPromptManifestError(
            "Hyperpriors runtime action ontology file must contain a JSON object.",
            details={"path": str(path)},
        )
    return parsed
