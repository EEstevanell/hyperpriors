from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.config.resolver import ResolvedConfig, resolve_config
from hypergoal.config.schema import ConfigValidationError
from hypergoal.config.secrets import SecretBackendUnavailableError
from hypergoal.optimization.hyperpriors.llm.config import (
    normalize_openai_compatible_endpoint,
    resolve_hyperpriors_llm_runtime_config,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsAuthenticationError,
    HyperpriorsConfigError,
)


def test_normalize_openai_endpoint_accepts_host_only() -> None:
    normalized = normalize_openai_compatible_endpoint("http://127.0.0.1:1234")
    assert normalized == "http://127.0.0.1:1234/v1"


def test_normalize_openai_endpoint_rejects_unsupported_path() -> None:
    with pytest.raises(HyperpriorsConfigError, match="base path ending in `/v1`"):
        normalize_openai_compatible_endpoint("https://example.test/not-v1")


def test_normalize_openai_endpoint_rejects_embedded_credentials() -> None:
    with pytest.raises(HyperpriorsConfigError, match="embedded credentials"):
        normalize_openai_compatible_endpoint("https://user:pass@example.test")


def test_normalize_openai_endpoint_accepts_nested_v1_path() -> None:
    normalized = normalize_openai_compatible_endpoint(
        "https://example.test/inference/v1"
    )
    assert normalized == "https://example.test/inference/v1"


def test_normalize_openai_endpoint_rejects_non_base_endpoint_path() -> None:
    with pytest.raises(HyperpriorsConfigError, match="ending in `/v1`"):
        normalize_openai_compatible_endpoint("https://example.test/v1/chat/completions")


def test_resolve_runtime_config_uses_env_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        env={
            "API_KEY": "top-secret",
        },
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "lmstudio",
            "llm.api_key_envs": ["API_KEY"],
            "llm.dataset_description": "IMDb binary sentiment task.",
        },
    )

    config = resolve_hyperpriors_llm_runtime_config(
        resolved=resolved,
        environ={"API_KEY": "top-secret"},
    )
    assert config.endpoint_url == "http://127.0.0.1:1234/v1"
    assert config.model == "mistral-local"
    assert config.provider_profile == "lmstudio"
    assert config.prompt_encodings == ("hscn_v4", "toons")
    assert config.dataset_description == "IMDb binary sentiment task."
    assert config.api_key_source == "env_pool"
    assert config.api_key == "top-secret"
    assert config.api_keys == ("top-secret",)
    assert config.configured_api_key_env == "API_KEY"
    assert config.configured_api_key_envs == ("API_KEY",)
    assert config.credential_lookup_error is None


def test_resolve_runtime_config_uses_pooled_env_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        env={
            "API_KEY_A": "top-secret-a",
            "API_KEY_B": "top-secret-b",
        },
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "openai",
            "llm.api_key_envs": ["API_KEY_A", "API_KEY_B"],
            "llm.api_key_pool_start_index": 1,
        },
    )

    config = resolve_hyperpriors_llm_runtime_config(
        resolved=resolved,
        environ={
            "API_KEY_A": "top-secret-a",
            "API_KEY_B": "top-secret-b",
        },
    )

    assert config.api_key_source == "env_pool"
    assert config.api_key == "top-secret-b"
    assert config.api_keys == ("top-secret-a", "top-secret-b")
    assert config.configured_api_key_env == "API_KEY_B"
    assert config.configured_api_key_envs == ("API_KEY_A", "API_KEY_B")
    assert config.api_key_pool_start_index == 1
    assert config.rate_limit_cooldown_s == 60.0
    assert config.rate_limit_max_wait_s == 43200.0
    assert config.temperature == 0.0
    assert config.max_output_tokens is None
    assert config.max_repair_attempts == 3
    assert config.reasoning_effort is None


def test_resolve_runtime_config_uses_explicit_retry_and_decoding_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        env={
            "API_KEY_A": "top-secret-a",
            "API_KEY_B": "top-secret-b",
        },
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "openai",
            "llm.api_key_envs": ["API_KEY_A", "API_KEY_B"],
            "llm.rate_limit_cooldown_s": 15.5,
            "llm.rate_limit_max_wait_s": 900.0,
            "llm.temperature": 0.6,
            "llm.max_output_tokens": 32768,
            "llm.max_repair_attempts": 1,
            "llm.reasoning_effort": "LOW",
        },
    )

    config = resolve_hyperpriors_llm_runtime_config(
        resolved=resolved,
        environ={
            "API_KEY_A": "top-secret-a",
            "API_KEY_B": "top-secret-b",
        },
    )

    assert config.rate_limit_cooldown_s == 15.5
    assert config.rate_limit_max_wait_s == 900.0
    assert config.temperature == 0.6
    assert config.max_output_tokens == 32768
    assert config.max_repair_attempts == 1
    assert config.reasoning_effort == "low"


def test_resolve_runtime_config_rejects_unknown_reasoning_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ConfigValidationError, match="low, medium, high"):
        _resolve_with_flags(
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            flags={"llm.reasoning_effort": "max"},
        )


def test_resolve_runtime_config_rejects_mixed_pooled_and_single_key_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "openai",
            "llm.api_key_envs": ["API_KEY_A", "API_KEY_B"],
            "llm.api_key_keyring": "dev.api.key",
        },
    )

    with pytest.raises(HyperpriorsConfigError, match="cannot be combined"):
        resolve_hyperpriors_llm_runtime_config(
            resolved=resolved,
            environ={
                "API_KEY_A": "top-secret-a",
                "API_KEY_B": "top-secret-b",
            },
        )


def test_resolve_runtime_config_rejects_missing_pooled_env_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "openai",
            "llm.api_key_envs": ["API_KEY_A", "API_KEY_B"],
        },
    )

    with pytest.raises(HyperpriorsConfigError, match="Every env var named"):
        resolve_hyperpriors_llm_runtime_config(
            resolved=resolved,
            environ={"API_KEY_A": "top-secret-a"},
        )


def test_resolve_runtime_config_rejects_out_of_range_pool_start_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "openai",
            "llm.api_key_envs": ["API_KEY_A", "API_KEY_B"],
            "llm.api_key_pool_start_index": 2,
        },
    )

    with pytest.raises(HyperpriorsConfigError, match="api_key_pool_start_index"):
        resolve_hyperpriors_llm_runtime_config(
            resolved=resolved,
            environ={
                "API_KEY_A": "top-secret-a",
                "API_KEY_B": "top-secret-b",
            },
        )


def test_resolve_runtime_config_tracks_keyring_unavailable_without_failing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "lmstudio",
            "llm.api_key_keyring": "dev.api.key",
        },
    )

    def _unavailable_secret(name: str) -> str | None:
        _ = name
        raise SecretBackendUnavailableError("Keyring unavailable in test.")

    config = resolve_hyperpriors_llm_runtime_config(
        resolved=resolved,
        secret_getter=_unavailable_secret,
    )
    assert config.api_key is None
    assert config.api_key_source == "none"
    assert config.provider_profile == "lmstudio"
    assert config.prompt_encodings == ("hscn_v4", "toons")
    assert config.credential_lookup_error == "Keyring unavailable in test."

    with pytest.raises(HyperpriorsAuthenticationError, match="requires credentials"):
        config.require_credentials()


def test_resolve_runtime_config_requires_endpoint_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(tmp_path=tmp_path, monkeypatch=monkeypatch, flags={})
    with pytest.raises(HyperpriorsConfigError, match="llm.endpoint_url"):
        resolve_hyperpriors_llm_runtime_config(resolved=resolved)


def test_resolve_runtime_config_requires_provider_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
        },
    )
    with pytest.raises(HyperpriorsConfigError, match="llm.provider_profile"):
        resolve_hyperpriors_llm_runtime_config(resolved=resolved)


def test_resolve_runtime_config_rejects_unknown_prompt_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolve_with_flags(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        flags={
            "llm.endpoint_url": "http://127.0.0.1:1234",
            "llm.model": "mistral-local",
            "llm.provider_profile": "lmstudio",
            "llm.prompt_encodings": "hscn_v4,not_real",
        },
    )
    with pytest.raises(HyperpriorsConfigError, match="llm.prompt_encodings"):
        resolve_hyperpriors_llm_runtime_config(resolved=resolved)


def _resolve_with_flags(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: dict[str, object],
    env: dict[str, str] | None = None,
) -> ResolvedConfig:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='hypergoal-test'\n",
        encoding="utf-8",
    )
    return resolve_config(
        scope="all",
        flag_overrides=flags,
        environ={} if env is None else env,
        start_path=project_root,
    )
