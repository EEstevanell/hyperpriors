from __future__ import annotations

import importlib

import pytest

from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    validate_payload_against_schema,
)


def test_schema_validation_requires_optional_jsonschema_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import_module = importlib.import_module

    def _fake_import_module(name: str, package: str | None = None):
        if name == "jsonschema":
            raise ImportError("jsonschema missing")
        return original_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_module)
    with pytest.raises(
        HyperpriorsConfigError, match="optional dependency `jsonschema`"
    ):
        validate_payload_against_schema(
            payload={"k": 1},
            schema={"type": "object"},
        )
