"""Hyperpriors prompt bundle facade and strict rendering APIs."""

from __future__ import annotations

from collections.abc import Mapping
import json

from hypergoal.optimization.hyperpriors.llm.types import LLMRequest
from hypergoal.optimization.hyperpriors.prompts.loader import load_prompt_bundle
from hypergoal.optimization.hyperpriors.prompts.hierarchical.contracts import (
    render_hierarchical_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts.single_chunk.contracts import (
    render_single_chunk_prompt_contract_sections,
)
from hypergoal.optimization.hyperpriors.prompts.renderer import (
    render_loaded_prompt_bundle,
)
from hypergoal.optimization.hyperpriors.prompts.types import (
    HyperpriorsPromptBundleNotFoundError,
    HyperpriorsPromptError,
    HyperpriorsPromptManifestError,
    HyperpriorsPromptMissingVariableError,
    HyperpriorsPromptTemplateError,
    HyperpriorsPromptUnknownVariableError,
    LoadedPromptBundle,
    PromptManifest,
    PromptResponseContract,
    PromptStrategy,
    RenderedPromptBundle,
)


def render_prompt_bundle(
    *,
    strategy: str,
    version: str,
    variables: Mapping[str, object],
) -> RenderedPromptBundle:
    """Render one strategy/version prompt bundle with strict validation."""

    loaded_bundle = load_prompt_bundle(strategy=strategy, version=version)
    effective_variables = _with_response_contract_variables(
        bundle=loaded_bundle,
        variables=variables,
    )
    return render_loaded_prompt_bundle(
        bundle=loaded_bundle,
        variables=effective_variables,
    )


def build_prompted_llm_request(
    *,
    strategy: str,
    version: str,
    variables: Mapping[str, object],
    run_id: str,
    generation: int,
    model: str,
    max_output_tokens: int | None,
    temperature: float = 0.0,
    seed: int | None = None,
    timeout_s: float = 30.0,
    metadata: Mapping[str, str] | None = None,
    reasoning_effort: str | None = None,
) -> LLMRequest:
    """Build an `LLMRequest` from a prompt bundle render result."""

    rendered = render_prompt_bundle(
        strategy=strategy,
        version=version,
        variables=variables,
    )
    return LLMRequest(
        run_id=run_id,
        generation=generation,
        model=model,
        system_prompt=rendered.system_prompt,
        user_prompt=rendered.user_prompt,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        seed=seed,
        timeout_s=timeout_s,
        prompt_id=rendered.prompt_id,
        prompt_version=rendered.prompt_version,
        metadata=dict(metadata or {}),
        reasoning_effort=reasoning_effort,
    )


__all__ = [
    "HyperpriorsPromptBundleNotFoundError",
    "HyperpriorsPromptError",
    "HyperpriorsPromptManifestError",
    "HyperpriorsPromptMissingVariableError",
    "HyperpriorsPromptTemplateError",
    "HyperpriorsPromptUnknownVariableError",
    "LoadedPromptBundle",
    "PromptManifest",
    "PromptResponseContract",
    "PromptStrategy",
    "RenderedPromptBundle",
    "build_prompted_llm_request",
    "load_prompt_bundle",
    "render_prompt_bundle",
]


def _with_response_contract_variables(
    *,
    bundle: LoadedPromptBundle,
    variables: Mapping[str, object],
) -> dict[str, object]:
    response_contract = bundle.manifest.response_contract
    merged: dict[str, object] = dict(variables)
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_schema_name",
        value=response_contract.schema_id,
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_allowed_top_level_keys",
        value=", ".join(response_contract.allowed_top_level_keys),
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_forbidden_keys",
        value=(
            ", ".join(response_contract.forbidden_keys)
            if len(response_contract.forbidden_keys) > 0
            else "(none)"
        ),
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_task",
        value="\n".join(f"- {line}" for line in response_contract.task_instructions),
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_field_descriptions",
        value="\n".join(
            f"- {name}: {description}"
            for name, description in response_contract.field_descriptions.items()
        ),
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_line_grammar",
        value=(
            "\n".join(f"- {line}" for line in response_contract.line_grammar)
            if len(response_contract.line_grammar) > 0
            else "(none)"
        ),
    )
    _setdefault_if_allowed(
        bundle=bundle,
        merged=merged,
        key="response_contract_expected_json",
        value=json.dumps(
            response_contract.expected_json_output,
            ensure_ascii=True,
            indent=2,
        ),
    )
    if bundle.manifest.strategy == "single_chunk":
        contract_sections = render_single_chunk_prompt_contract_sections(
            stage=bundle.manifest.version
        )
        for key, value in contract_sections.items():
            _setdefault_if_allowed(
                bundle=bundle,
                merged=merged,
                key=key,
                value=value,
            )
    if bundle.manifest.strategy == "hierarchical":
        contract_sections = render_hierarchical_prompt_contract_sections(
            stage=bundle.manifest.version
        )
        for key, value in contract_sections.items():
            _setdefault_if_allowed(
                bundle=bundle,
                merged=merged,
                key=key,
                value=value,
            )
    return merged


def _setdefault_if_allowed(
    *,
    bundle: LoadedPromptBundle,
    merged: dict[str, object],
    key: str,
    value: object,
) -> None:
    if key in bundle.manifest.allowed_vars:
        merged.setdefault(key, value)
