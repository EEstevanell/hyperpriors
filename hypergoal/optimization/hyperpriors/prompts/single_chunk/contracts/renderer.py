"""Render single-chunk prompt-contract sections from strategy-local contracts."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import cast

from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.prompts.shared.runtime_action_ontology import (
    load_runtime_action_ontology,
)
from hypergoal.optimization.hyperpriors.prompts.types import (
    HyperpriorsPromptManifestError,
)

_CONTRACT_DIR = Path(__file__).resolve().parent
_CONTRACT_FILE = _CONTRACT_DIR.parent / "analysis" / "prompt_contract.json"
_SCHEMA_FILE = _CONTRACT_DIR / "analysis_prompt_contract.schema.json"
_SUPPORTED_STAGES = frozenset(("analysis", "actions"))


def render_single_chunk_prompt_contract_sections(*, stage: str) -> dict[str, str]:
    """Render single-chunk-specific prompt contract sections for one stage."""

    if stage not in _SUPPORTED_STAGES:
        raise HyperpriorsPromptManifestError(
            "Unsupported single-chunk prompt-contract stage.",
            details={"stage": stage, "supported": sorted(_SUPPORTED_STAGES)},
        )
    contract = _load_validated_single_chunk_prompt_contract()
    allowlists = cast(dict[str, list[str]], contract["stage_allowlists"])
    allowed_actions = tuple(allowlists.get(stage, []))
    ontology = load_runtime_action_ontology()
    actions = cast(dict[str, dict[str, object]], ontology["actions"])

    _validate_stage_allowlist_actions(
        stage=stage,
        allowed_actions=allowed_actions,
        actions=actions,
    )

    if stage == "analysis":
        return {
            "action_surface_legend": _render_rules(
                cast(list[str], contract["surface_legend"])
            ),
        }

    return {
        "action_surface_legend": _render_rules(
            cast(list[str], contract["surface_legend"])
        ),
        "action_semantics": _render_action_semantics(
            actions=actions,
            allowed_actions=allowed_actions,
        ),
        "allowed_actions_exhaustive": _render_allowed_actions_exhaustive(
            stage=stage,
            actions=actions,
            allowed_actions=allowed_actions,
        ),
        "unknown_handling": _render_rules(
            cast(list[str], contract["unknown_handling"])
        ),
        "forbidden_assumptions": _render_forbidden_assumptions(
            rules=cast(list[str], contract["forbidden_assumptions"]),
            runtime_owned_fields=cast(list[str], ontology["runtime_owned_fields"]),
        ),
        "language_policy": _render_rules(cast(list[str], contract["language_policy"])),
    }


def _render_rules(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _render_action_semantics(
    *,
    actions: dict[str, dict[str, object]],
    allowed_actions: tuple[str, ...],
) -> str:
    if len(allowed_actions) == 0:
        return "- This stage is analysis-only and emits no actions."
    lines: list[str] = []
    for action_type in allowed_actions:
        spec = actions[action_type]
        description = spec.get("description")
        if not isinstance(description, str) or not description:
            raise HyperpriorsPromptManifestError(
                "Runtime action ontology description must be a non-empty string.",
                details={"action_type": action_type},
            )
        lines.append(f"- {action_type}: {description}")
    return "\n".join(lines)


def _render_allowed_actions_exhaustive(
    *,
    stage: str,
    actions: dict[str, dict[str, object]],
    allowed_actions: tuple[str, ...],
) -> str:
    lines: list[str] = []
    if len(allowed_actions) == 0:
        lines.append(
            f"- Stage `{stage}` allows no action outputs. Emit no `actions` entries."
        )
        return "\n".join(lines)

    for action_type in allowed_actions:
        spec = actions[action_type]
        required_fields = _expect_string_list(
            spec.get("required_fields"),
            field="required_fields",
            action_type=action_type,
        )
        field_types = _expect_string_dict(
            spec.get("field_types"),
            field="field_types",
            action_type=action_type,
        )
        example = spec.get("example")
        if not isinstance(example, dict):
            raise HyperpriorsPromptManifestError(
                "Runtime action ontology example must be an object.",
                details={"action_type": action_type},
            )
        lines.append(f"- {action_type}:")
        lines.append(f"  required fields: {', '.join(required_fields)}")
        lines.append(
            "  field types: "
            + ", ".join(f"{name}={field_types[name]}" for name in required_fields)
        )
        lines.append(
            "  example: "
            + json.dumps(example, ensure_ascii=True, separators=(",", ":"))
        )
    lines.append(
        "- Any action type not listed above is invalid and must not be emitted."
    )
    return "\n".join(lines)


def _render_forbidden_assumptions(
    *,
    rules: list[str],
    runtime_owned_fields: list[str],
) -> str:
    lines = list(rules)
    lines.append(
        "Runtime-owned fields: " + ", ".join(sorted(set(runtime_owned_fields))) + "."
    )
    return _render_rules(lines)


def _expect_string_list(
    value: object,
    *,
    field: str,
    action_type: str,
) -> list[str]:
    if not isinstance(value, list) or len(value) == 0:
        raise HyperpriorsPromptManifestError(
            "Runtime action ontology field must be a non-empty string list.",
            details={"action_type": action_type, "field": field},
        )
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise HyperpriorsPromptManifestError(
                "Runtime action ontology list must contain non-empty strings only.",
                details={"action_type": action_type, "field": field},
            )
        out.append(item)
    return out


def _expect_string_dict(
    value: object,
    *,
    field: str,
    action_type: str,
) -> dict[str, str]:
    if not isinstance(value, dict) or len(value) == 0:
        raise HyperpriorsPromptManifestError(
            "Runtime action ontology field must be a non-empty object.",
            details={"action_type": action_type, "field": field},
        )
    out: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise HyperpriorsPromptManifestError(
                "Runtime action ontology object keys must be non-empty strings.",
                details={"action_type": action_type, "field": field},
            )
        if not isinstance(item, str) or not item:
            raise HyperpriorsPromptManifestError(
                "Runtime action ontology object values must be non-empty strings.",
                details={"action_type": action_type, "field": field, "key": key},
            )
        out[key] = item
    return out


def _validate_stage_allowlist_actions(
    *,
    stage: str,
    allowed_actions: tuple[str, ...],
    actions: dict[str, dict[str, object]],
) -> None:
    unknown = sorted({item for item in allowed_actions if item not in actions})
    if unknown:
        raise HyperpriorsPromptManifestError(
            "Single-chunk prompt contract allowlist references unknown action types.",
            details={"stage": stage, "unknown_actions": unknown},
        )


@lru_cache(maxsize=1)
def _load_validated_single_chunk_prompt_contract() -> dict[str, object]:
    schema = _load_json(path=_SCHEMA_FILE)
    payload = _load_json(path=_CONTRACT_FILE)
    validate_payload_against_schema(payload=payload, schema=schema)
    return payload


def _load_json(*, path: Path) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HyperpriorsPromptManifestError(
            "Single-chunk prompt contract file must be valid JSON.",
            details={"path": str(path), "line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(parsed, dict):
        raise HyperpriorsPromptManifestError(
            "Single-chunk prompt contract file must contain a JSON object.",
            details={"path": str(path)},
        )
    return parsed
