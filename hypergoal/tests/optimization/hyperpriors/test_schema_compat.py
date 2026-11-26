from __future__ import annotations

from hypergoal.optimization.hyperpriors.llm.schema_compat import (
    has_unresolved_local_refs,
    inline_local_defs,
    rewrite_nullable_enums_as_anyof,
)


def test_inline_local_defs_removes_local_defs_references() -> None:
    schema = {
        "type": "object",
        "required": ["x"],
        "properties": {"x": {"$ref": "#/$defs/X"}},
        "$defs": {
            "X": {
                "type": "object",
                "required": ["value"],
                "properties": {"value": {"type": "string"}},
            }
        },
    }

    inlined = inline_local_defs(schema)

    assert has_unresolved_local_refs(schema) is True
    assert has_unresolved_local_refs(inlined) is False
    assert "$defs" not in inlined


def test_inline_local_defs_keeps_unknown_local_ref_for_explicit_failure() -> None:
    schema = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/Missing"}},
        "$defs": {},
    }

    inlined = inline_local_defs(schema)

    assert has_unresolved_local_refs(inlined) is True


def test_rewrite_nullable_enums_as_anyof_preserves_non_null_enum_values() -> None:
    schema = {
        "type": "object",
        "properties": {
            "strength": {
                "description": "Nullable semantic strength.",
                "enum": ["weak", "moderate", "strong", None],
            }
        },
    }

    rewritten = rewrite_nullable_enums_as_anyof(schema)

    strength = rewritten["properties"]["strength"]
    assert "enum" not in strength
    assert strength["description"] == "Nullable semantic strength."
    assert strength["anyOf"] == [
        {
            "description": "Nullable semantic strength.",
            "enum": ["weak", "moderate", "strong"],
        },
        {"type": "null"},
    ]
