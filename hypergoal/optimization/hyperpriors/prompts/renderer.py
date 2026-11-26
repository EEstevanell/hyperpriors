"""Strict template rendering for Hyperpriors prompt bundles."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import re

from hypergoal.optimization.hyperpriors.prompts.types import (
    HyperpriorsPromptMissingVariableError,
    HyperpriorsPromptTemplateError,
    HyperpriorsPromptUnknownVariableError,
    LoadedPromptBundle,
    RenderedPromptBundle,
)

_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def render_loaded_prompt_bundle(
    *,
    bundle: LoadedPromptBundle,
    variables: Mapping[str, object],
) -> RenderedPromptBundle:
    """Render one loaded prompt bundle with strict placeholder validation."""

    system_placeholders = _extract_placeholders(
        template=bundle.system_template,
        template_name="system.txt",
    )
    user_placeholders = _extract_placeholders(
        template=bundle.user_template,
        template_name="user.txt",
    )
    template_placeholders = system_placeholders | user_placeholders

    allowed_vars = bundle.manifest.allowed_vars
    undeclared_placeholders = sorted(template_placeholders - allowed_vars)
    if undeclared_placeholders:
        raise HyperpriorsPromptTemplateError(
            "Prompt template references placeholders not declared in manifest.",
            details={
                "undeclared_placeholders": undeclared_placeholders,
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    missing_required_placeholders = sorted(
        set(bundle.manifest.required_vars) - template_placeholders
    )
    if missing_required_placeholders:
        raise HyperpriorsPromptTemplateError(
            "Prompt manifest required_vars must appear in at least one template.",
            details={
                "missing_required_placeholders": missing_required_placeholders,
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    runtime_keys = set(variables.keys())
    unknown_runtime_vars = sorted(runtime_keys - allowed_vars)
    if unknown_runtime_vars:
        raise HyperpriorsPromptUnknownVariableError(
            "Runtime variables include undeclared keys.",
            details={
                "unknown_runtime_vars": unknown_runtime_vars,
                "allowed_vars": sorted(allowed_vars),
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    missing_required_runtime_vars = sorted(
        set(bundle.manifest.required_vars) - runtime_keys
    )
    if missing_required_runtime_vars:
        raise HyperpriorsPromptMissingVariableError(
            "Prompt rendering missing required runtime variables.",
            details={
                "missing_required_vars": missing_required_runtime_vars,
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    missing_placeholder_values = sorted(template_placeholders - runtime_keys)
    if missing_placeholder_values:
        raise HyperpriorsPromptMissingVariableError(
            "Prompt templates include placeholders without runtime values.",
            details={
                "missing_placeholder_values": missing_placeholder_values,
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    rendered_system = _render_template(
        template=bundle.system_template,
        template_name="system.txt",
        values=variables,
    )
    rendered_user = _render_template(
        template=bundle.user_template,
        template_name="user.txt",
        values=variables,
    )

    unconsumed_runtime_vars = sorted(runtime_keys - template_placeholders)
    disallowed_unconsumed_runtime_vars = sorted(
        set(unconsumed_runtime_vars) - set(bundle.manifest.optional_vars)
    )
    if disallowed_unconsumed_runtime_vars:
        raise HyperpriorsPromptUnknownVariableError(
            "Runtime variables must be consumed by templates unless marked optional.",
            details={
                "disallowed_unconsumed_runtime_vars": disallowed_unconsumed_runtime_vars,
                "optional_vars": list(bundle.manifest.optional_vars),
                "prompt_id": bundle.manifest.prompt_id,
                "prompt_version": bundle.manifest.version,
            },
        )

    return RenderedPromptBundle(
        prompt_id=bundle.manifest.prompt_id,
        prompt_version=bundle.manifest.version,
        strategy=bundle.manifest.strategy,
        system_prompt=rendered_system,
        user_prompt=rendered_user,
        system_prompt_sha256=_sha256(rendered_system),
        user_prompt_sha256=_sha256(rendered_user),
    )


def _extract_placeholders(*, template: str, template_name: str) -> set[str]:
    _, placeholders = _parse_template(
        template=template,
        template_name=template_name,
        serialized_values=None,
    )
    return placeholders


def _render_template(
    *,
    template: str,
    template_name: str,
    values: Mapping[str, object],
) -> str:
    serialized_values = {key: _serialize_value(values[key]) for key in values}
    rendered, _ = _parse_template(
        template=template,
        template_name=template_name,
        serialized_values=serialized_values,
    )
    return rendered


def _parse_template(
    *,
    template: str,
    template_name: str,
    serialized_values: Mapping[str, str] | None,
) -> tuple[str, set[str]]:
    output_parts: list[str] = []
    placeholders: set[str] = set()
    index = 0

    while index < len(template):
        if template.startswith("{{", index):
            close_index = template.find("}}", index + 2)
            if close_index < 0:
                raise HyperpriorsPromptTemplateError(
                    "Prompt template has an unmatched '{{' token.",
                    details={"template": template_name, "offset": index},
                )

            token = template[index + 2 : close_index]
            if "{" in token or "}" in token or not _IDENTIFIER_RE.fullmatch(token):
                raise HyperpriorsPromptTemplateError(
                    "Prompt template has a malformed placeholder token.",
                    details={
                        "template": template_name,
                        "offset": index,
                        "token": token,
                    },
                )

            placeholders.add(token)
            if serialized_values is not None:
                replacement = serialized_values.get(token)
                if replacement is None:
                    raise HyperpriorsPromptMissingVariableError(
                        "Prompt template placeholder is missing a runtime value.",
                        details={"template": template_name, "placeholder": token},
                    )
                output_parts.append(replacement)
            index = close_index + 2
            continue

        if template.startswith("}}", index):
            raise HyperpriorsPromptTemplateError(
                "Prompt template has an unmatched '}}' token.",
                details={"template": template_name, "offset": index},
            )

        output_parts.append(template[index])
        index += 1

    return "".join(output_parts), placeholders


def _serialize_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
