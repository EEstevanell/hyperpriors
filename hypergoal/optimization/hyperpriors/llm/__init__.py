"""Shared LLM backbone for Hyperpriors."""

from hypergoal.optimization.hyperpriors.llm.config import (
    HyperpriorsLLMRuntimeConfig,
    normalize_openai_compatible_endpoint,
    resolve_hyperpriors_llm_runtime_config,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsAuthenticationError,
    HyperpriorsCapabilityMismatchError,
    HyperpriorsConfigError,
    HyperpriorsContextBudgetExceededError,
    HyperpriorsDependencyMissingError,
    HyperpriorsLLMError,
    HyperpriorsProviderSchemaCompatibilityError,
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.encodings import (
    EncodedPromptArtifact,
    PromptArtifactEncoder,
    PromptArtifactKind,
    PromptArtifactPacket,
    JSONV1PromptArtifactEncoder,
    available_prompt_encoders,
    encode_prompt_artifact_with_priority,
    get_prompt_encoder,
)
from hypergoal.optimization.hyperpriors.llm.executor import (
    StructuredExecutionResult,
    StructuredOutputExecutor,
)
from hypergoal.optimization.hyperpriors.llm.providers.openai_compatible import (
    OpenAIClient,
    OpenAICompatibleAdapter,
)
from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.optimization.hyperpriors.llm.types import (
    CapabilityProfile,
    LLMGateway,
    LLMRequest,
    LLMResponse,
)

__all__ = [
    "CapabilityProfile",
    "HyperpriorsAuthenticationError",
    "HyperpriorsCapabilityMismatchError",
    "HyperpriorsConfigError",
    "HyperpriorsContextBudgetExceededError",
    "HyperpriorsDependencyMissingError",
    "HyperpriorsLLMError",
    "HyperpriorsLLMRuntimeConfig",
    "HyperpriorsProviderSchemaCompatibilityError",
    "HyperpriorsSchemaValidationError",
    "HyperpriorsTransportError",
    "LLMGateway",
    "LLMRequest",
    "LLMResponse",
    "OpenAIClient",
    "OpenAICompatibleAdapter",
    "StructuredExecutionResult",
    "StructuredOutputExecutor",
    "EncodedPromptArtifact",
    "JSONV1PromptArtifactEncoder",
    "PromptArtifactEncoder",
    "PromptArtifactKind",
    "PromptArtifactPacket",
    "available_prompt_encoders",
    "encode_prompt_artifact_with_priority",
    "get_prompt_encoder",
    "load_schema",
    "normalize_openai_compatible_endpoint",
    "resolve_hyperpriors_llm_runtime_config",
    "validate_payload_against_schema",
]
