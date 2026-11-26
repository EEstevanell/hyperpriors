"""Typed errors for the Hyperpriors shared LLM backbone."""

from __future__ import annotations

from collections.abc import Mapping


class HyperpriorsLLMError(RuntimeError):
    """Base class for Hyperpriors LLM integration failures."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.details: dict[str, object] = dict(details or {})


class HyperpriorsCapabilityMismatchError(HyperpriorsLLMError):
    """Raised when endpoint/model capabilities do not satisfy configured policy."""


class HyperpriorsContextBudgetExceededError(HyperpriorsLLMError):
    """Raised when prompt/context exceeds configured budget."""


class HyperpriorsSchemaValidationError(HyperpriorsLLMError):
    """Raised when model output is not valid JSON or fails schema validation."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
        raw_content: str | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.raw_content: str | None = raw_content


class HyperpriorsTemplateEchoError(HyperpriorsSchemaValidationError):
    """Raised when a schema-valid payload copies prompt template placeholders."""


class HyperpriorsProviderSchemaCompatibilityError(HyperpriorsLLMError):
    """Raised when a provider-facing response schema uses unsupported constructs."""


class HyperpriorsTransportError(HyperpriorsLLMError):
    """Raised when the transport layer fails to execute an LLM request."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
        raw_content: str | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.raw_content: str | None = raw_content


class HyperpriorsAuthenticationError(HyperpriorsLLMError):
    """Raised when credentials are missing or rejected by endpoint policy."""


class HyperpriorsConfigError(HyperpriorsLLMError):
    """Raised when LLM integration config is missing or invalid."""


class HyperpriorsDependencyMissingError(HyperpriorsLLMError):
    """Raised when optional dependencies required by configured path are missing."""
