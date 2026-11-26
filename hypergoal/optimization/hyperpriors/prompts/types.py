"""Typed contracts and errors for Hyperpriors prompt bundles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from hypergoal.optimization.hyperpriors.llm.encodings.types import PromptArtifactKind

PromptStrategy = Literal["single_chunk", "hierarchical"]


class HyperpriorsPromptError(RuntimeError):
    """Base class for Hyperpriors prompt loading/rendering failures."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.details: dict[str, object] = dict(details or {})


class HyperpriorsPromptBundleNotFoundError(HyperpriorsPromptError):
    """Raised when a strategy/version prompt bundle cannot be found."""


class HyperpriorsPromptManifestError(HyperpriorsPromptError):
    """Raised when a prompt manifest is missing or malformed."""


class HyperpriorsPromptTemplateError(HyperpriorsPromptError):
    """Raised when prompt templates contain invalid placeholder syntax."""


class HyperpriorsPromptMissingVariableError(HyperpriorsPromptError):
    """Raised when required runtime variables are missing for rendering."""


class HyperpriorsPromptUnknownVariableError(HyperpriorsPromptError):
    """Raised when runtime variables are undeclared or disallowed."""


@dataclass(frozen=True, slots=True)
class PromptResponseContract:
    """Validated output contract for one prompt bundle stage."""

    schema_filename: str
    schema_id: str
    json_only: bool
    allowed_top_level_keys: tuple[str, ...]
    field_descriptions: Mapping[str, str]
    forbidden_keys: tuple[str, ...]
    line_grammar: tuple[str, ...]
    task_instructions: tuple[str, ...]
    expected_json_output: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class PromptManifest:
    """Validated prompt manifest model for one strategy/version bundle."""

    prompt_id: str
    strategy: PromptStrategy
    version: str
    required_vars: tuple[str, ...]
    optional_vars: tuple[str, ...]
    artifact_encoder_compatibility: Mapping[PromptArtifactKind, tuple[str, ...]]
    response_contract: PromptResponseContract
    shared_system_fragments: tuple[str, ...] = ()

    @property
    def allowed_vars(self) -> frozenset[str]:
        """Return all allowed runtime variable names."""

        return frozenset((*self.required_vars, *self.optional_vars))

    def compatible_encoders(
        self, *, artifact_kind: PromptArtifactKind
    ) -> tuple[str, ...]:
        """Return prompt-supported encoders for one artifact kind."""

        encoders = self.artifact_encoder_compatibility.get(artifact_kind)
        if encoders is None:
            return ()
        return tuple(encoders)


@dataclass(frozen=True, slots=True)
class LoadedPromptBundle:
    """Loaded prompt bundle resources for one strategy/version."""

    manifest: PromptManifest
    system_template: str
    user_template: str


@dataclass(frozen=True, slots=True)
class RenderedPromptBundle:
    """Rendered prompts and deterministic identity metadata."""

    prompt_id: str
    prompt_version: str
    strategy: PromptStrategy
    system_prompt: str
    user_prompt: str
    system_prompt_sha256: str
    user_prompt_sha256: str
