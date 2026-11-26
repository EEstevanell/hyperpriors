"""Deterministic JSON encoder for prompt artifacts."""

from __future__ import annotations

import json

from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.llm.encodings.types import (
    EncodedPromptArtifact,
    PromptArtifactKind,
    PromptArtifactPacket,
)


class JSONV1PromptArtifactEncoder:
    """Encodes prompt artifacts as canonical compact JSON text."""

    def name(self) -> str:
        return "json_v1"

    def supports(self, *, kind: PromptArtifactKind) -> bool:
        _ = kind
        return True

    def encode(self, *, packet: PromptArtifactPacket) -> EncodedPromptArtifact:
        try:
            encoded_json = json.dumps(
                packet.payload,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
        except TypeError as exc:
            raise HyperpriorsConfigError(
                "json_v1 encoder failed to serialize prompt artifact payload.",
                details={
                    "encoder": self.name(),
                    "artifact_kind": packet.kind,
                    "error_type": type(exc).__name__,
                },
            ) from exc

        text = f"JSON-v1|kind={packet.kind}\n{encoded_json}"
        return EncodedPromptArtifact(
            kind=packet.kind,
            format_id=self.name(),
            text=text,
            stats={
                "chars": len(text),
                "json_chars": len(encoded_json),
            },
        )
