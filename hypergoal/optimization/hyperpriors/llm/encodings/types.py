"""Typed prompt artifact encoding contracts for Hyperpriors LLM integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

PromptArtifactKind = Literal["budgets", "action_surface", "evidence", "analysis"]


@dataclass(frozen=True, slots=True)
class PromptArtifactPacket:
    """Structured prompt artifact before serialization."""

    kind: PromptArtifactKind
    payload: object


@dataclass(frozen=True, slots=True)
class EncodedPromptArtifact:
    """Encoded prompt artifact plus format metadata."""

    kind: PromptArtifactKind
    format_id: str
    text: str
    stats: dict[str, int | str]


class PromptArtifactEncoder(Protocol):
    """Protocol for encoding prompt artifact packets."""

    def name(self) -> str:
        """Return stable encoder key used in config/selection."""

    def supports(self, *, kind: PromptArtifactKind) -> bool:
        """Return whether this encoder supports the given artifact kind."""

    def encode(self, *, packet: PromptArtifactPacket) -> EncodedPromptArtifact:
        """Encode one prompt artifact packet."""
