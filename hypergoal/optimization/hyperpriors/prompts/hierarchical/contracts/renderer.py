"""Render hierarchical prompt-contract sections from stage-local contracts."""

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
_SCHEMA_FILE = _CONTRACT_DIR / "stage_prompt_contract.schema.json"
_STAGE_DIR = _CONTRACT_DIR.parent
_CONTRACT_FILES: dict[str, Path] = {
    "cluster_assessment": _STAGE_DIR / "cluster_assessment" / "prompt_contract.json",
    "algorithm_assessment": (
        _STAGE_DIR / "algorithm_assessment" / "prompt_contract.json"
    ),
    "parameter_refinement": (
        _STAGE_DIR / "parameter_refinement" / "prompt_contract.json"
    ),
    "generation_memory": _STAGE_DIR / "generation_memory" / "prompt_contract.json",
}


def render_hierarchical_prompt_contract_sections(*, stage: str) -> dict[str, str]:
    """Render hierarchical stage-local prompt contract sections."""

    contract = _load_validated_hierarchical_prompt_contract(stage=stage)
    stage_name = contract.get("stage")
    if stage_name != stage:
        raise HyperpriorsPromptManifestError(
            "Hierarchical prompt contract stage does not match requested stage.",
            details={"stage": stage, "contract_stage": stage_name},
        )

    sections = {
        "hierarchical_contract_output_rules": _render_rules(
            cast(list[str], contract["output_rules"])
        ),
        "hierarchical_contract_binding_rules": _render_rules(
            cast(list[str], contract["binding_rules"])
        ),
        "hierarchical_contract_unknown_handling": _render_rules(
            cast(list[str], contract["unknown_handling"])
        ),
        "hierarchical_contract_forbidden_assumptions": _render_rules(
            cast(list[str], contract["forbidden_assumptions"])
        ),
    }

    action_allowlist = cast(list[str], contract.get("action_allowlist", []))
    if len(action_allowlist) > 0:
        ontology = load_runtime_action_ontology()
        actions = cast(dict[str, dict[str, object]], ontology["actions"])
        _validate_action_allowlist(
            stage=stage,
            allowlist=action_allowlist,
            actions=actions,
        )
        sections["hierarchical_contract_action_semantics"] = _render_action_semantics(
            actions=actions,
            allowed_actions=tuple(action_allowlist),
        )

    return sections


def _render_rules(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _render_action_semantics(
    *,
    actions: dict[str, dict[str, object]],
    allowed_actions: tuple[str, ...],
) -> str:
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


def _validate_action_allowlist(
    *,
    stage: str,
    allowlist: list[str],
    actions: dict[str, dict[str, object]],
) -> None:
    unknown = sorted(
        {action_type for action_type in allowlist if action_type not in actions}
    )
    if unknown:
        raise HyperpriorsPromptManifestError(
            "Hierarchical prompt contract references unknown action types.",
            details={"stage": stage, "unknown_actions": unknown},
        )


@lru_cache(maxsize=None)
def _load_validated_hierarchical_prompt_contract(*, stage: str) -> dict[str, object]:
    contract_path = _CONTRACT_FILES.get(stage)
    if contract_path is None:
        raise HyperpriorsPromptManifestError(
            "Unsupported hierarchical prompt-contract stage.",
            details={"stage": stage, "supported": sorted(_CONTRACT_FILES)},
        )
    schema = _load_json(path=_SCHEMA_FILE)
    payload = _load_json(path=contract_path)
    validate_payload_against_schema(payload=payload, schema=schema)
    return payload


def _load_json(*, path: Path) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HyperpriorsPromptManifestError(
            "Hierarchical prompt contract file must be valid JSON.",
            details={"path": str(path), "line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(parsed, dict):
        raise HyperpriorsPromptManifestError(
            "Hierarchical prompt contract file must contain a JSON object.",
            details={"path": str(path)},
        )
    return parsed
