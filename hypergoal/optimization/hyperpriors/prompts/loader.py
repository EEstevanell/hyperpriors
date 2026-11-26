"""Package-resource loader for Hyperpriors prompt bundles."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
import json
import re
from typing import cast

from hypergoal.optimization.hyperpriors.llm.schema_validation import load_schema
from hypergoal.optimization.hyperpriors.llm.encodings.types import PromptArtifactKind
from hypergoal.optimization.hyperpriors.prompts.types import (
    HyperpriorsPromptBundleNotFoundError,
    HyperpriorsPromptManifestError,
    LoadedPromptBundle,
    PromptManifest,
    PromptResponseContract,
    PromptStrategy,
)

_ALLOWED_STRATEGIES: frozenset[str] = frozenset(("single_chunk", "hierarchical"))
_VERSION_RE = re.compile(r"^(v[0-9]+|[a-z_][a-z0-9_]*)$")
_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_SHARED_SYSTEM_FRAGMENTS_PLACEHOLDER = "{{shared_system_fragments}}"
_ARTIFACT_KIND_KEYS: tuple[PromptArtifactKind, ...] = (
    "budgets",
    "action_surface",
    "evidence",
    "analysis",
)


@dataclass(frozen=True, slots=True)
class _ManifestPayload:
    prompt_id: str
    strategy: str
    version: str
    required_vars: tuple[str, ...]
    optional_vars: tuple[str, ...]
    artifact_encoder_compatibility: dict[PromptArtifactKind, tuple[str, ...]]
    shared_system_fragments: tuple[str, ...]
    response_contract: PromptResponseContract


def load_prompt_bundle(*, strategy: str, version: str) -> LoadedPromptBundle:
    """Load one prompt bundle from package resources only."""

    _validate_strategy(strategy)
    _validate_version(version)

    prompts_root = resources.files("hypergoal.optimization.hyperpriors.prompts")
    bundle_dir = prompts_root.joinpath(strategy, version)
    if not bundle_dir.is_dir():
        raise HyperpriorsPromptBundleNotFoundError(
            "Prompt bundle not found for strategy/version.",
            details={"strategy": strategy, "version": version},
        )

    manifest_payload = _load_manifest_payload(
        strategy=strategy,
        version=version,
        manifest_text=_read_bundle_text(
            bundle_dir=bundle_dir, filename="manifest.json"
        ),
    )
    manifest = PromptManifest(
        prompt_id=manifest_payload.prompt_id,
        strategy=_cast_strategy(manifest_payload.strategy),
        version=manifest_payload.version,
        required_vars=manifest_payload.required_vars,
        optional_vars=manifest_payload.optional_vars,
        artifact_encoder_compatibility=manifest_payload.artifact_encoder_compatibility,
        shared_system_fragments=manifest_payload.shared_system_fragments,
        response_contract=manifest_payload.response_contract,
    )

    return LoadedPromptBundle(
        manifest=manifest,
        system_template=_compose_system_template(
            bundle_dir=bundle_dir,
            shared_system_fragments=manifest_payload.shared_system_fragments,
        ),
        user_template=_read_bundle_text(bundle_dir=bundle_dir, filename="user.txt"),
    )


def _compose_system_template(
    *,
    bundle_dir: resources.abc.Traversable,
    shared_system_fragments: tuple[str, ...],
) -> str:
    system_template = _read_bundle_text(bundle_dir=bundle_dir, filename="system.txt")
    fragments = _read_shared_system_fragments(shared_system_fragments)
    return _replace_shared_system_fragments_placeholder(
        system_template=system_template,
        fragments=fragments,
        bundle_dir=bundle_dir,
    )


def _replace_shared_system_fragments_placeholder(
    *,
    system_template: str,
    fragments: tuple[str, ...],
    bundle_dir: resources.abc.Traversable,
) -> str:
    placeholder_count = system_template.count(_SHARED_SYSTEM_FRAGMENTS_PLACEHOLDER)
    if placeholder_count > 1:
        raise HyperpriorsPromptManifestError(
            "Prompt bundle system.txt may reference shared_system_fragments only once.",
            details={"bundle_path": str(bundle_dir), "filename": "system.txt"},
        )

    if len(fragments) == 0:
        if placeholder_count > 0:
            raise HyperpriorsPromptManifestError(
                "Prompt bundle system.txt references shared_system_fragments but manifest declares none.",
                details={"bundle_path": str(bundle_dir), "filename": "system.txt"},
            )
        return system_template

    if placeholder_count == 0:
        raise HyperpriorsPromptManifestError(
            "Prompt bundle manifest declares shared_system_fragments but system.txt does not reference {{shared_system_fragments}}.",
            details={"bundle_path": str(bundle_dir), "filename": "system.txt"},
        )

    rendered_fragments = "\n\n".join(
        fragment for fragment in fragments if fragment.strip()
    )
    return system_template.replace(
        _SHARED_SYSTEM_FRAGMENTS_PLACEHOLDER,
        rendered_fragments,
        1,
    )


def _read_bundle_text(*, bundle_dir: resources.abc.Traversable, filename: str) -> str:
    file_path = bundle_dir.joinpath(filename)
    if not file_path.is_file():
        raise HyperpriorsPromptBundleNotFoundError(
            "Prompt bundle file is missing.",
            details={"bundle_path": str(bundle_dir), "filename": filename},
        )
    return file_path.read_text(encoding="utf-8")


def _load_manifest_payload(
    *,
    strategy: str,
    version: str,
    manifest_text: str,
) -> _ManifestPayload:
    try:
        parsed = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest must be valid JSON.",
            details={
                "strategy": strategy,
                "version": version,
                "line": exc.lineno,
                "column": exc.colno,
            },
        ) from exc

    if not isinstance(parsed, dict):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest must be a JSON object.",
            details={"strategy": strategy, "version": version},
        )

    allowed_keys = {
        "prompt_id",
        "strategy",
        "version",
        "required_vars",
        "optional_vars",
        "artifact_encoder_compatibility",
        "shared_system_fragments",
        "response_contract",
    }
    unknown_keys = sorted(set(parsed.keys()) - allowed_keys)
    if unknown_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest includes unsupported keys.",
            details={
                "unknown_keys": unknown_keys,
                "strategy": strategy,
                "version": version,
            },
        )

    required_keys = {
        "prompt_id",
        "strategy",
        "version",
        "required_vars",
        "artifact_encoder_compatibility",
        "response_contract",
    }
    missing_keys = sorted(required_keys - set(parsed.keys()))
    if missing_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest is missing required keys.",
            details={
                "missing_keys": missing_keys,
                "strategy": strategy,
                "version": version,
            },
        )

    prompt_id = _require_non_empty_string(
        parsed.get("prompt_id"), field_name="prompt_id"
    )
    manifest_strategy = _require_non_empty_string(
        parsed.get("strategy"), field_name="strategy"
    )
    manifest_version = _require_non_empty_string(
        parsed.get("version"), field_name="version"
    )
    required_vars = _parse_identifier_list(
        parsed.get("required_vars"),
        field_name="required_vars",
    )
    optional_vars = _parse_identifier_list(
        parsed.get("optional_vars", []),
        field_name="optional_vars",
    )
    artifact_encoder_compatibility = _parse_artifact_encoder_compatibility(
        parsed.get("artifact_encoder_compatibility")
    )
    shared_system_fragments = _parse_identifier_list(
        parsed.get("shared_system_fragments", []),
        field_name="shared_system_fragments",
    )
    response_contract = _parse_response_contract(parsed.get("response_contract"))

    if manifest_strategy != strategy:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest strategy does not match requested strategy.",
            details={
                "manifest_strategy": manifest_strategy,
                "requested_strategy": strategy,
                "version": version,
            },
        )
    if manifest_version != version:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest version does not match requested version.",
            details={
                "manifest_version": manifest_version,
                "requested_version": version,
                "strategy": strategy,
            },
        )

    overlap = sorted(set(required_vars) & set(optional_vars))
    if overlap:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest required_vars and optional_vars must be disjoint.",
            details={"overlap": overlap, "strategy": strategy, "version": version},
        )

    return _ManifestPayload(
        prompt_id=prompt_id,
        strategy=manifest_strategy,
        version=manifest_version,
        required_vars=required_vars,
        optional_vars=optional_vars,
        artifact_encoder_compatibility=artifact_encoder_compatibility,
        shared_system_fragments=shared_system_fragments,
        response_contract=response_contract,
    )


def _read_shared_system_fragments(
    fragment_ids: tuple[str, ...],
) -> tuple[str, ...]:
    if len(fragment_ids) == 0:
        return ()

    prompts_root = resources.files("hypergoal.optimization.hyperpriors.prompts")
    fragment_dir = prompts_root.joinpath("shared", "system_fragments")
    fragments: list[str] = []
    for fragment_id in fragment_ids:
        fragment_path = fragment_dir.joinpath(f"{fragment_id}.txt")
        if not fragment_path.is_file():
            raise HyperpriorsPromptManifestError(
                "Prompt manifest references an unknown shared_system_fragment.",
                details={"fragment_id": fragment_id, "fragment_dir": str(fragment_dir)},
            )
        fragments.append(fragment_path.read_text(encoding="utf-8"))
    return tuple(fragments)


def _validate_strategy(strategy: str) -> None:
    if strategy not in _ALLOWED_STRATEGIES:
        raise HyperpriorsPromptBundleNotFoundError(
            "Unsupported prompt strategy.",
            details={"strategy": strategy, "allowed": sorted(_ALLOWED_STRATEGIES)},
        )


def _cast_strategy(strategy: str) -> PromptStrategy:
    if strategy not in _ALLOWED_STRATEGIES:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest contains an unsupported strategy.",
            details={"strategy": strategy, "allowed": sorted(_ALLOWED_STRATEGIES)},
        )
    return cast(PromptStrategy, strategy)


def _validate_version(version: str) -> None:
    if not _VERSION_RE.fullmatch(version):
        raise HyperpriorsPromptBundleNotFoundError(
            "Prompt version must be semantic identifier or 'v<integer>'.",
            details={"version": version},
        )


def _require_non_empty_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HyperpriorsPromptManifestError(
            f"Prompt manifest field '{field_name}' must be a non-empty string.",
            details={"field": field_name},
        )
    return value


def _parse_identifier_list(value: object, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise HyperpriorsPromptManifestError(
            f"Prompt manifest field '{field_name}' must be a list of identifiers.",
            details={"field": field_name},
        )

    parsed_items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise HyperpriorsPromptManifestError(
                f"Prompt manifest field '{field_name}' must contain strings only.",
                details={"field": field_name},
            )
        if not _IDENTIFIER_RE.fullmatch(item):
            raise HyperpriorsPromptManifestError(
                f"Prompt manifest field '{field_name}' has an invalid identifier.",
                details={"field": field_name, "identifier": item},
            )
        parsed_items.append(item)

    seen: set[str] = set()
    duplicates: set[str] = set()
    for item in parsed_items:
        if item in seen:
            duplicates.add(item)
            continue
        seen.add(item)

    if duplicates:
        sorted_duplicates = sorted(duplicates)
        raise HyperpriorsPromptManifestError(
            f"Prompt manifest field '{field_name}' has duplicate identifiers.",
            details={"field": field_name, "duplicates": sorted_duplicates},
        )
    return tuple(parsed_items)


def _parse_artifact_encoder_compatibility(
    value: object,
) -> dict[PromptArtifactKind, tuple[str, ...]]:
    if not isinstance(value, dict):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest field 'artifact_encoder_compatibility' must be an object.",
            details={"field": "artifact_encoder_compatibility"},
        )

    unknown_keys = sorted(set(value.keys()) - set(_ARTIFACT_KIND_KEYS))
    if unknown_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest artifact encoder compatibility has unsupported artifact keys.",
            details={
                "field": "artifact_encoder_compatibility",
                "unknown_keys": unknown_keys,
                "supported_keys": list(_ARTIFACT_KIND_KEYS),
            },
        )

    parsed: dict[PromptArtifactKind, tuple[str, ...]] = {}
    for key in _ARTIFACT_KIND_KEYS:
        if key not in value:
            continue
        parsed_encoders = _parse_identifier_list(
            value.get(key), field_name=f"artifact_encoder_compatibility.{key}"
        )
        if len(parsed_encoders) == 0:
            raise HyperpriorsPromptManifestError(
                "Prompt manifest artifact compatibility entries must be non-empty.",
                details={"field": f"artifact_encoder_compatibility.{key}"},
            )
        parsed[key] = parsed_encoders
    return parsed


def _parse_response_contract(value: object) -> PromptResponseContract:
    if not isinstance(value, dict):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest field 'response_contract' must be an object.",
            details={"field": "response_contract"},
        )

    allowed_keys = {
        "schema_filename",
        "schema_id",
        "json_only",
        "allowed_top_level_keys",
        "field_descriptions",
        "forbidden_keys",
        "line_grammar",
        "task_instructions",
        "expected_json_output",
    }
    unknown_keys = sorted(set(value.keys()) - allowed_keys)
    if unknown_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract has unsupported keys.",
            details={"field": "response_contract", "unknown_keys": unknown_keys},
        )

    required_keys = {
        "schema_filename",
        "schema_id",
        "json_only",
        "allowed_top_level_keys",
        "field_descriptions",
        "task_instructions",
        "expected_json_output",
    }
    missing_keys = sorted(required_keys - set(value.keys()))
    if missing_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract is missing required keys.",
            details={"field": "response_contract", "missing_keys": missing_keys},
        )

    schema_filename = _require_non_empty_string(
        value.get("schema_filename"), field_name="response_contract.schema_filename"
    )
    schema_id = _require_non_empty_string(
        value.get("schema_id"), field_name="response_contract.schema_id"
    )
    json_only = value.get("json_only")
    if not isinstance(json_only, bool):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.json_only must be a boolean.",
            details={"field": "response_contract.json_only"},
        )

    allowed_top_level_keys = _parse_identifier_list(
        value.get("allowed_top_level_keys"),
        field_name="response_contract.allowed_top_level_keys",
    )

    field_descriptions = value.get("field_descriptions")
    if not isinstance(field_descriptions, dict):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.field_descriptions must be an object.",
            details={"field": "response_contract.field_descriptions"},
        )
    parsed_field_descriptions: dict[str, str] = {}
    for key, item in field_descriptions.items():
        if not isinstance(key, str) or not _IDENTIFIER_RE.fullmatch(key):
            raise HyperpriorsPromptManifestError(
                "Prompt manifest response_contract.field_descriptions keys must be identifiers.",
                details={"field": "response_contract.field_descriptions", "key": key},
            )
        if not isinstance(item, str) or not item.strip():
            raise HyperpriorsPromptManifestError(
                "Prompt manifest response_contract.field_descriptions values must be non-empty strings.",
                details={"field": "response_contract.field_descriptions", "key": key},
            )
        parsed_field_descriptions[key] = item

    forbidden_keys = _parse_identifier_list(
        value.get("forbidden_keys", []),
        field_name="response_contract.forbidden_keys",
    )
    line_grammar = _parse_string_list(
        value.get("line_grammar", []),
        field_name="response_contract.line_grammar",
    )
    task_instructions = _parse_string_list(
        value.get("task_instructions"),
        field_name="response_contract.task_instructions",
    )
    if len(task_instructions) == 0:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.task_instructions must be non-empty.",
            details={"field": "response_contract.task_instructions"},
        )

    expected_json_output = value.get("expected_json_output")
    if not isinstance(expected_json_output, dict):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.expected_json_output must be an object.",
            details={"field": "response_contract.expected_json_output"},
        )
    if list(expected_json_output.keys()) != list(allowed_top_level_keys):
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.expected_json_output keys must match allowed_top_level_keys exactly and preserve the same order.",
            details={
                "field": "response_contract.expected_json_output",
                "expected_keys": list(allowed_top_level_keys),
                "actual_keys": list(expected_json_output.keys()),
            },
        )

    if tuple(parsed_field_descriptions.keys()) != allowed_top_level_keys:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract.field_descriptions keys must match allowed_top_level_keys exactly and preserve the same order.",
            details={
                "field": "response_contract.field_descriptions",
                "expected_keys": list(allowed_top_level_keys),
                "actual_keys": list(parsed_field_descriptions.keys()),
            },
        )

    loaded_schema = load_schema(schema_filename)
    loaded_schema_id = loaded_schema.get("$id")
    if not isinstance(loaded_schema_id, str) or loaded_schema_id != schema_id:
        raise HyperpriorsPromptManifestError(
            "Prompt manifest response_contract schema_id does not match schema file $id.",
            details={
                "field": "response_contract.schema_id",
                "schema_filename": schema_filename,
                "manifest_schema_id": schema_id,
                "loaded_schema_id": loaded_schema_id,
            },
        )

    return PromptResponseContract(
        schema_filename=schema_filename,
        schema_id=schema_id,
        json_only=json_only,
        allowed_top_level_keys=allowed_top_level_keys,
        field_descriptions=parsed_field_descriptions,
        forbidden_keys=forbidden_keys,
        line_grammar=line_grammar,
        task_instructions=task_instructions,
        expected_json_output=cast(dict[str, object], dict(expected_json_output)),
    )


def _parse_string_list(value: object, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise HyperpriorsPromptManifestError(
            f"Prompt manifest field '{field_name}' must be a list of strings.",
            details={"field": field_name},
        )
    parsed: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise HyperpriorsPromptManifestError(
                f"Prompt manifest field '{field_name}' must contain non-empty strings.",
                details={"field": field_name},
            )
        parsed.append(item)
    return tuple(parsed)
