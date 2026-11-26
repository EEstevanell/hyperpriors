"""Registry and selection helpers for prompt artifact encoders."""

from __future__ import annotations

from collections.abc import Sequence

from hypergoal.optimization.hyperpriors.llm.encodings.hscn_v4 import (
    HSCNV4PromptArtifactEncoder,
)
from hypergoal.optimization.hyperpriors.llm.encodings.json_v1 import (
    JSONV1PromptArtifactEncoder,
)
from hypergoal.optimization.hyperpriors.llm.encodings.toons import (
    ToonsPromptArtifactEncoder,
)
from hypergoal.optimization.hyperpriors.llm.encodings.types import (
    EncodedPromptArtifact,
    PromptArtifactEncoder,
    PromptArtifactPacket,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
    HyperpriorsDependencyMissingError,
)

_ENCODER_REGISTRY: dict[str, PromptArtifactEncoder] = {
    "hscn_v4": HSCNV4PromptArtifactEncoder(),
    "json_v1": JSONV1PromptArtifactEncoder(),
    "toons": ToonsPromptArtifactEncoder(),
}


def available_prompt_encoders() -> tuple[str, ...]:
    """Return stable sorted encoder keys."""

    return tuple(sorted(_ENCODER_REGISTRY.keys()))


def get_prompt_encoder(name: str) -> PromptArtifactEncoder:
    """Resolve one encoder by key or raise typed config error."""

    encoder = _ENCODER_REGISTRY.get(name)
    if encoder is None:
        raise HyperpriorsConfigError(
            "Unsupported `llm.prompt_encodings` value.",
            details={
                "prompt_encoder": name,
                "supported": sorted(_ENCODER_REGISTRY.keys()),
            },
        )
    return encoder


def encode_prompt_artifact_with_priority(
    *,
    packet: PromptArtifactPacket,
    preferred_encoders: Sequence[str],
) -> EncodedPromptArtifact:
    """Encode one artifact using the first compatible encoder in priority order."""

    if len(preferred_encoders) == 0:
        raise HyperpriorsConfigError(
            "No prompt encoders configured for LLM prompt artifact encoding.",
            details={"artifact_kind": packet.kind},
        )

    attempted: list[str] = []
    skipped_missing_dependency: list[dict[str, object]] = []
    for name in preferred_encoders:
        encoder = get_prompt_encoder(name)
        attempted.append(name)
        if not encoder.supports(kind=packet.kind):
            continue
        try:
            return encoder.encode(packet=packet)
        except HyperpriorsDependencyMissingError as exc:
            skipped_missing_dependency.append(
                {
                    "prompt_encoder": name,
                    "error": str(exc),
                    "details": exc.details,
                }
            )
            continue

    raise HyperpriorsConfigError(
        "Configured prompt encoders are not compatible with prompt artifact kind.",
        details={
            "artifact_kind": packet.kind,
            "configured_encoders": list(preferred_encoders),
            "attempted": attempted,
            "skipped_missing_dependency": skipped_missing_dependency,
        },
    )
