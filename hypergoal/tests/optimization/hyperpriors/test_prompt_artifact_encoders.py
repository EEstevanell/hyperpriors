from __future__ import annotations

import builtins
import types

import pytest

from hypergoal.optimization.hyperpriors.llm.encodings import (
    available_prompt_encoders,
    encode_prompt_artifact_with_priority,
    get_prompt_encoder,
)
from hypergoal.optimization.hyperpriors.llm.encodings.types import PromptArtifactPacket
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsConfigError,
)


def test_available_prompt_encoders_include_builtin_and_core() -> None:
    assert available_prompt_encoders() == (
        "hscn_v4",
        "json_v1",
        "toons",
    )


def test_hscn_v4_encoder_groups_targets_by_algorithm_with_inline_options() -> None:
    encoder = get_prompt_encoder("hscn_v4")
    payload = {
        "targets": [
            {
                "target": "CountVectorizer_stop_words",
                "target_family": "parameter",
                "options": ["english", "None"],
            },
            {
                "target": "CountVectorizer_analyzer",
                "target_family": "parameter",
                "options": ["word", "char", "char_wb"],
            },
            {
                "target": "LinearSVC_loss",
                "target_family": "parameter",
                "options": ["hinge", "squared_hinge"],
            },
        ],
    }
    encoded = encoder.encode(
        packet=PromptArtifactPacket(kind="action_surface", payload=payload)
    )
    assert encoded.format_id == "hscn_v4"
    assert encoded.text.startswith("HSCN-v4|chunk=tier1.global|kind=categorical_only|")
    assert "groups=2" in encoded.text
    assert "ALG|CountVectorizer|1" in encoded.text
    assert (
        'TGT|"CountVectorizer_stop_words"|[["english",1.0],["None",1.0]]'
        in encoded.text
    )
    assert (
        'TGT|"CountVectorizer_analyzer"|'
        '[["word",1.0],["char",1.0],["char_wb",1.0]]' in encoded.text
    )
    assert "ALG|LinearSVC|1" in encoded.text


def test_hscn_v4_encoder_renders_structure_targets_with_json_string_target_token() -> (
    None
):
    encoder = get_prompt_encoder("hscn_v4")
    payload = {
        "targets": [
            {
                "target": "__START__",
                "target_family": "algorithm_edge",
                "options": ["LinearSVC", "LogisticRegression", "__END__"],
            },
        ],
    }
    encoded = encoder.encode(
        packet=PromptArtifactPacket(kind="action_surface", payload=payload)
    )
    assert "ALG|ALGORITHM_EDGE|1" in encoded.text
    assert (
        'TGT|"__START__"|'
        '[["LinearSVC",1.0],["LogisticRegression",1.0],["__END__",1.0]]' in encoded.text
    )


def test_hscn_v4_encoder_rejects_categorical_target_missing_target_family() -> None:
    encoder = get_prompt_encoder("hscn_v4")
    payload = {
        "targets": [
            {
                "target": "CountVectorizer_stop_words",
                "options": ["english", "None"],
            }
        ]
    }
    with pytest.raises(HyperpriorsConfigError, match="target_family"):
        _ = encoder.encode(
            packet=PromptArtifactPacket(kind="action_surface", payload=payload)
        )


def test_priority_selection_uses_first_compatible_encoder() -> None:
    encoded = encode_prompt_artifact_with_priority(
        packet=PromptArtifactPacket(kind="budgets", payload={"max_actions": 4}),
        preferred_encoders=("hscn_v4", "json_v1"),
    )
    assert encoded.format_id == "json_v1"
    assert encoded.text.startswith("JSON-v1|kind=budgets")


def test_toons_encoder_raises_typed_error_when_dependency_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = __import__(
        "hypergoal.optimization.hyperpriors.llm.encodings.toons",
        fromlist=["_import_toons", "ToonsPromptArtifactEncoder"],
    )

    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals_: object | None = None,
        locals_: object | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "toons":
            raise ImportError("toons not available in test")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    with pytest.raises(
        HyperpriorsConfigError, match="Required core dependency `toons`"
    ):
        module.ToonsPromptArtifactEncoder().encode(
            packet=PromptArtifactPacket(kind="budgets", payload={"a": 1})
        )


def test_toons_encoder_uses_toons_dumps_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = __import__(
        "hypergoal.optimization.hyperpriors.llm.encodings.toons",
        fromlist=["ToonsPromptArtifactEncoder"],
    )
    fake_toons = types.SimpleNamespace(
        dumps=lambda payload: f"TOONS<{payload['value']}>"  # type: ignore[index]
    )
    monkeypatch.setattr(module, "_import_toons", lambda: fake_toons)
    encoded = module.ToonsPromptArtifactEncoder().encode(
        packet=PromptArtifactPacket(kind="analysis", payload={"value": "ok"})
    )

    assert encoded.format_id == "toons"
    assert encoded.text.endswith("TOONS<ok>")


def test_priority_selection_fails_when_toons_core_dependency_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals_: object | None = None,
        locals_: object | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "toons":
            raise ImportError("toons not available in test")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    with pytest.raises(
        HyperpriorsConfigError, match="Required core dependency `toons`"
    ):
        _ = encode_prompt_artifact_with_priority(
            packet=PromptArtifactPacket(kind="budgets", payload={"max_actions": 4}),
            preferred_encoders=("toons", "json_v1"),
        )
