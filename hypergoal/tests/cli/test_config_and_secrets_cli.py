from __future__ import annotations

import json
from pathlib import Path

import pytest

import hypergoal.cli.config as config_cli
import hypergoal.cli.secrets as secrets_cli
from hypergoal.cli.main import main
from hypergoal.config.secrets import (
    SecretBackendInfo,
    SecretBackendUnavailableError,
)


def _prepare_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    project_root = tmp_path / "project"
    (project_root / "nested").mkdir(parents=True)
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )
    monkeypatch.chdir(project_root / "nested")
    return project_root


def test_cli_config_init_set_and_resolved_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()

    assert main(["config", "set", "llm.model", "gpt-test", "--scope", "project"]) == 0
    capsys.readouterr()

    assert (
        main(
            [
                "config",
                "list",
                "--resolved",
                "--origins",
                "--json",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["schema_version"] == "v1"
    assert isinstance(payload["items"], list)

    by_key = {item["key"]: item for item in payload["items"]}
    assert by_key["llm.model"]["value"] == "gpt-test"
    assert by_key["llm.model"]["origin"] == "project"


def test_cli_config_invalid_value_returns_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()

    assert (
        main(["config", "set", "llm.max_retries", "not_an_int", "--scope", "project"])
        == 10
    )
    captured = capsys.readouterr()
    assert "Invalid value for 'llm.max_retries'" in captured.err
    assert "non-negative integer" in captured.err
    assert "Fix:" in captured.err


def test_cli_usage_error_returns_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "set"]) == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err.lower()


def test_config_get_unknown_key_returns_validation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["config", "get", "unknown.key"]) == 10
    captured = capsys.readouterr()
    assert "Unknown config key" in captured.err
    assert "Fix:" in captured.err


def test_config_set_unknown_key_returns_validation_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["config", "set", "unknown.key", "x"]) == 10
    captured = capsys.readouterr()
    assert "Unknown config key" in captured.err
    assert "Fix:" in captured.err


def test_secrets_status_json_uses_single_env_pool_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "config",
                "set",
                "llm.api_key_envs",
                '["API_KEY"]',
                "--value-json",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    capsys.readouterr()
    monkeypatch.setenv("API_KEY", "secret-token")

    monkeypatch.setattr(
        secrets_cli,
        "describe_secret_backend",
        lambda: SecretBackendInfo(keyring_available=False, provider=None),
    )

    assert main(["secrets", "status", "--json"]) == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["schema_version"] == "v1"
    assert payload["backend"]["keyring_available"] is False
    assert payload["items"][0]["name"] == "llm.api_key"
    assert payload["items"][0]["resolvable"] is True
    assert payload["items"][0]["source"] == "env"


def test_secrets_status_json_uses_env_pool_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "config",
                "set",
                "llm.api_key_envs",
                '["API_KEY_A","API_KEY_B"]',
                "--value-json",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    capsys.readouterr()
    monkeypatch.setenv("API_KEY_A", "secret-token-a")
    monkeypatch.setenv("API_KEY_B", "secret-token-b")

    monkeypatch.setattr(
        secrets_cli,
        "describe_secret_backend",
        lambda: SecretBackendInfo(keyring_available=False, provider=None),
    )

    assert main(["secrets", "status", "--json"]) == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["items"][0]["name"] == "llm.api_key"
    assert payload["items"][0]["configured"] is True
    assert payload["items"][0]["resolvable"] is True
    assert payload["items"][0]["source"] == "env"

    assert (
        main(
            [
                "config",
                "list",
                "--resolved",
                "--origins",
                "--json",
            ]
        )
        == 0
    )
    resolved_payload = json.loads(capsys.readouterr().out.strip())
    by_key = {item["key"]: item for item in resolved_payload["items"]}
    assert by_key["llm.api_key_envs"]["value"] == ["API_KEY_A", "API_KEY_B"]
    assert by_key["llm.api_key"]["value"] == "configured_via_env_pool"


def test_secrets_status_requires_keyring_when_only_keyring_reference_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["config", "init", "--scope", "project"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "config",
                "set",
                "llm.api_key_keyring",
                "llm-dev-key",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    capsys.readouterr()

    monkeypatch.setattr(
        secrets_cli,
        "describe_secret_backend",
        lambda: SecretBackendInfo(keyring_available=False, provider=None),
    )

    assert main(["secrets", "status"]) == 11
    captured = capsys.readouterr()
    assert "keyring" in captured.err.lower()


def test_config_set_virtual_api_key_uses_keyring_by_default_on_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(config_cli, "_is_interactive_tty", lambda: True)
    monkeypatch.setattr(
        config_cli, "_read_secret_from_input", lambda: "very-secret-value"
    )

    captured_secret: dict[str, str] = {}

    def _fake_set_secret(name: str, value: str) -> None:
        captured_secret["name"] = name
        captured_secret["value"] = value

    monkeypatch.setattr(config_cli, "set_secret", _fake_set_secret)

    assert main(["config", "set", "llm.api_key", "--scope", "project"]) == 0
    capsys.readouterr()

    assert captured_secret["name"] == "hypergoal.llm.api_key"
    assert captured_secret["value"] == "very-secret-value"

    assert (
        main(
            [
                "config",
                "list",
                "--resolved",
                "--origins",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip())
    by_key = {item["key"]: item for item in payload["items"]}
    assert by_key["llm.api_key"]["value"] == "configured_via_keyring"
    assert by_key["llm.api_key"]["origin"] == "project"


def test_config_set_virtual_api_key_requires_routing_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(config_cli, "_is_interactive_tty", lambda: False)

    assert main(["config", "set", "llm.api_key"]) == 10
    captured = capsys.readouterr()
    assert "requires explicit routing" in captured.err


def test_config_set_virtual_api_key_rejects_positional_secret_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)

    assert main(["config", "set", "llm.api_key", "very-secret-value"]) == 10
    captured = capsys.readouterr()
    assert "does not accept secret values as command arguments" in captured.err


def test_config_set_virtual_api_key_env_target_and_no_raw_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project_root = _prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(config_cli, "_is_interactive_tty", lambda: False)

    assert (
        main(
            [
                "config",
                "set",
                "llm.api_key",
                "--scope",
                "project",
                "--secret-target",
                "env",
            ]
        )
        == 10
    )
    capsys.readouterr()

    assert (
        main(
            [
                "config",
                "set",
                "llm.api_key",
                "--scope",
                "project",
                "--secret-target",
                "env",
                "--env-var",
                "API_KEY",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        main(
            [
                "config",
                "get",
                "llm.api_key_envs",
                "--scope",
                "project",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == '["API_KEY"]'

    project_config_path = project_root / ".hypergoal" / "config.json"
    payload = project_config_path.read_text(encoding="utf-8")
    assert "very-secret-value" not in payload


def test_config_set_virtual_api_key_returns_missing_dependency_when_no_keyring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_project(tmp_path, monkeypatch)
    monkeypatch.setattr(config_cli, "_is_interactive_tty", lambda: True)
    monkeypatch.setattr(
        config_cli, "_read_secret_from_input", lambda: "very-secret-value"
    )

    def _raise_missing_backend(name: str, value: str) -> None:
        _ = name, value
        raise SecretBackendUnavailableError("keyring missing")

    monkeypatch.setattr(config_cli, "set_secret", _raise_missing_backend)

    assert main(["config", "set", "llm.api_key"]) == 11
    captured = capsys.readouterr()
    assert "keyring missing" in captured.err
