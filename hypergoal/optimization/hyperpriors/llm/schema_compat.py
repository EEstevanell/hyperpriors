"""Provider-facing JSON schema compatibility helpers."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import copy

_LOCAL_DEFS_REF_PREFIX = "#/$defs/"


def inline_local_defs(schema: dict[str, object]) -> dict[str, object]:
    """Inline local `#/$defs/...` references in a JSON schema tree."""

    defs_raw = schema.get("$defs")
    if not isinstance(defs_raw, Mapping):
        return copy.deepcopy(schema)

    defs: dict[str, object] = {
        key: copy.deepcopy(value) for key, value in defs_raw.items()
    }

    def _resolve(node: object, *, stack: tuple[str, ...] = ()) -> object:
        if isinstance(node, list):
            return [_resolve(item, stack=stack) for item in node]
        if not isinstance(node, Mapping):
            return node

        ref_value = node.get("$ref")
        if isinstance(ref_value, str) and ref_value.startswith(_LOCAL_DEFS_REF_PREFIX):
            def_name = ref_value[len(_LOCAL_DEFS_REF_PREFIX) :]
            if def_name in stack or def_name not in defs:
                pass
            else:
                resolved_ref = _resolve(defs[def_name], stack=(*stack, def_name))
                sibling_items = {
                    key: _resolve(value, stack=stack)
                    for key, value in node.items()
                    if key not in {"$ref", "$defs"}
                }
                if len(sibling_items) == 0:
                    return resolved_ref
                if isinstance(resolved_ref, Mapping):
                    merged = {
                        str(key): copy.deepcopy(value)
                        for key, value in resolved_ref.items()
                    }
                    merged.update(sibling_items)
                    return merged
                return sibling_items

        resolved_dict: dict[str, object] = {}
        for key, value in node.items():
            if key == "$defs":
                continue
            resolved_dict[str(key)] = _resolve(value, stack=stack)
        return resolved_dict

    resolved = _resolve(copy.deepcopy(schema))
    assert isinstance(resolved, dict)
    return resolved


def has_unresolved_local_refs(schema: object) -> bool:
    """Return true if a schema tree still contains local `$defs` references."""

    if isinstance(schema, list):
        return any(has_unresolved_local_refs(item) for item in schema)
    if not isinstance(schema, Mapping):
        return False

    ref_value = schema.get("$ref")
    if isinstance(ref_value, str) and ref_value.startswith(_LOCAL_DEFS_REF_PREFIX):
        return True

    return any(has_unresolved_local_refs(value) for value in schema.values())


def strip_schema_keywords(
    schema: dict[str, object],
    *,
    keywords: Collection[str],
) -> dict[str, object]:
    """Return a deep-copied schema tree without the requested keywords."""

    blocked = frozenset(str(keyword) for keyword in keywords)

    def _strip(node: object) -> object:
        if isinstance(node, list):
            return [_strip(item) for item in node]
        if not isinstance(node, Mapping):
            return copy.deepcopy(node)

        stripped: dict[str, object] = {}
        for key, value in node.items():
            if str(key) in blocked:
                continue
            stripped[str(key)] = _strip(value)
        return stripped

    stripped = _strip(schema)
    assert isinstance(stripped, dict)
    return stripped


def rewrite_nullable_enums_as_anyof(schema: dict[str, object]) -> dict[str, object]:
    """Rewrite mixed `enum` + `null` nodes into `anyOf` branches.

    Some provider-side JSON-schema parsers reject enums that include `null`
    directly, even though the construct is valid JSON Schema. This helper keeps
    the non-null enum restriction while expressing nullability through an
    explicit `anyOf` branch.
    """

    def _rewrite(node: object) -> object:
        if isinstance(node, list):
            return [_rewrite(item) for item in node]
        if not isinstance(node, Mapping):
            return copy.deepcopy(node)

        rewritten_children = {str(key): _rewrite(value) for key, value in node.items()}

        enum_values = rewritten_children.get("enum")
        if not isinstance(enum_values, list) or None not in enum_values:
            return rewritten_children

        non_null_values = [value for value in enum_values if value is not None]
        if len(non_null_values) == len(enum_values):
            return rewritten_children

        nullable_type = rewritten_children.get("type")
        non_null_type: object | None = None
        if isinstance(nullable_type, list):
            surviving_types = [
                value
                for value in nullable_type
                if isinstance(value, str) and value != "null"
            ]
            if len(surviving_types) == 1:
                non_null_type = surviving_types[0]
            elif len(surviving_types) > 1:
                non_null_type = surviving_types
        elif isinstance(nullable_type, str) and nullable_type != "null":
            non_null_type = nullable_type

        branch_base = {
            key: value
            for key, value in rewritten_children.items()
            if key not in {"enum", "type"}
        }
        if len(non_null_values) == 0:
            return {**branch_base, "type": "null"}

        non_null_branch = dict(branch_base)
        if non_null_type is not None:
            non_null_branch["type"] = non_null_type
        non_null_branch["enum"] = non_null_values

        return {
            **branch_base,
            "anyOf": [
                non_null_branch,
                {"type": "null"},
            ],
        }

    rewritten = _rewrite(schema)
    assert isinstance(rewritten, dict)
    return rewritten


def find_schema_keyword_paths(
    schema: object,
    *,
    keywords: Collection[str],
) -> tuple[str, ...]:
    """Return JSON-style paths where the requested schema keywords appear."""

    targets = frozenset(str(keyword) for keyword in keywords)
    matches: list[str] = []

    def _walk(node: object, *, path: str) -> None:
        if isinstance(node, list):
            for index, item in enumerate(node):
                _walk(item, path=f"{path}[{index}]")
            return
        if not isinstance(node, Mapping):
            return

        for key, value in node.items():
            child_path = f"{path}.{key}"
            if str(key) in targets:
                matches.append(child_path)
            _walk(value, path=child_path)

    _walk(schema, path="$")
    return tuple(matches)
