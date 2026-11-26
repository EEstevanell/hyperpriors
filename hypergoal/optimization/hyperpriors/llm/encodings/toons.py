"""toons prompt artifact encoder."""

from __future__ import annotations

import json

from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
)
from hypergoal.optimization.hyperpriors.llm.encodings.types import (
    EncodedPromptArtifact,
    PromptArtifactKind,
    PromptArtifactPacket,
)


class ToonsPromptArtifactEncoder:
    """Encodes prompt artifacts using the `toons` library."""

    def name(self) -> str:
        return "toons"

    def supports(self, *, kind: PromptArtifactKind) -> bool:
        _ = kind
        return True

    def encode(self, *, packet: PromptArtifactPacket) -> EncodedPromptArtifact:
        toons_module = _import_toons()
        dumps_fn = getattr(toons_module, "dumps", None)
        if not callable(dumps_fn):
            raise HyperpriorsConfigError(
                "toons package does not expose callable `toons.dumps`.",
                details={"encoder": self.name()},
            )
        try:
            encoded_payload = dumps_fn(packet.payload)
        except Exception as exc:
            raise HyperpriorsConfigError(
                "toons failed to encode prompt artifact payload.",
                details={
                    "encoder": self.name(),
                    "artifact_kind": packet.kind,
                    "error_type": type(exc).__name__,
                },
            ) from exc
        if not isinstance(encoded_payload, str):
            raise HyperpriorsConfigError(
                "toons returned non-string encoded payload.",
                details={
                    "encoder": self.name(),
                    "artifact_kind": packet.kind,
                    "output_type": type(encoded_payload).__name__,
                },
            )
        text = f"TOONS|kind={packet.kind}\n{encoded_payload}"
        return EncodedPromptArtifact(
            kind=packet.kind,
            format_id=self.name(),
            text=text,
            stats={
                "chars": len(text),
                "json_chars": len(json.dumps(packet.payload, sort_keys=True)),
            },
        )


def _import_toons() -> object:
    try:
        import toons  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - import path tested via monkeypatch
        raise HyperpriorsConfigError(
            "Required core dependency `toons` is not importable. Reinstall project "
            "dependencies from `environment.yml`.",
            details={"missing_dependency": "toons", "encoder": "toons"},
        ) from exc
    return toons
