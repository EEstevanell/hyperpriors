from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergoal.config.resolver import resolve_config
from hypergoal.config.schema import ConfigValidationError
from hypergoal.config.store import load_config_values


def test_resolve_config_precedence_and_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    project_root = tmp_path / "project"
    (project_root / "nested").mkdir(parents=True)
    (project_root / "pyproject.toml").write_text(
        "[project]\nname='x'\n", encoding="utf-8"
    )

    user_config = home / ".config" / "hypergoal" / "config.json"
    user_config.parent.mkdir(parents=True, exist_ok=True)
    user_config.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "llm": {
                    "model": "user-model",
                    "max_retries": 7,
                    "api_key_keyring": "user-keyring-ref",
                },
                "hyperpriors": {"context": {}},
            }
        ),
        encoding="utf-8",
    )

    project_config = project_root / ".hypergoal" / "config.json"
    project_config.parent.mkdir(parents=True, exist_ok=True)
    project_config.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "llm": {
                    "model": "project-model",
                    "timeout_s": 42.0,
                    "api_key_envs": ["PROJECT_LLM_API_KEY_A", "PROJECT_LLM_API_KEY_B"],
                },
                "hyperpriors": {"context": {"max_targets": 19, "max_actions": 48}},
            }
        ),
        encoding="utf-8",
    )

    env = {
        "HYPERGOAL_LLM_ENDPOINT_URL": "https://example.invalid/v1",
        "HYPERGOAL_LLM_DATASET_DESCRIPTION": "dataset from env",
    }
    resolved = resolve_config(
        scope="all",
        flag_overrides={"llm.model": "flag-model"},
        environ=env,
        start_path=project_root / "nested",
    )

    assert resolved.entries["llm.model"].value == "flag-model"
    assert resolved.entries["llm.model"].origin == "flag"

    assert resolved.entries["llm.endpoint_url"].value == "https://example.invalid/v1"
    assert resolved.entries["llm.endpoint_url"].origin == "env"

    assert resolved.entries["llm.timeout_s"].value == 42.0
    assert resolved.entries["llm.timeout_s"].origin == "project"

    assert resolved.entries["llm.max_retries"].value == 7
    assert resolved.entries["llm.max_retries"].origin == "user"

    assert resolved.entries["llm.require_json_schema"].origin == "default"
    assert resolved.entries["llm.prompt_encodings"].value == "hscn_v4,toons"
    assert resolved.entries["llm.prompt_encodings"].origin == "default"
    assert resolved.entries["llm.dataset_description"].value == "dataset from env"
    assert resolved.entries["llm.dataset_description"].origin == "env"
    assert resolved.entries["llm.provider_profile"].value is None
    assert resolved.entries["llm.provider_profile"].origin == "default"
    assert resolved.entries["hyperpriors.context.max_targets"].value == 19
    assert resolved.entries["hyperpriors.context.max_actions"].value == 48
    assert resolved.entries["llm.api_key_envs"].value == [
        "PROJECT_LLM_API_KEY_A",
        "PROJECT_LLM_API_KEY_B",
    ]
    assert resolved.entries["llm.api_key"].value == "configured_via_env_pool"
    assert resolved.entries["llm.api_key"].origin == "project"


def test_resolve_project_scope_requires_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    with pytest.raises(ConfigValidationError):
        resolve_config(scope="project", start_path=tmp_path / "outside")


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "llm": {"model": "x", "unknown": "value"},
                "hyperpriors": {"context": {}},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigValidationError):
        load_config_values(config_path, allow_missing=False)


def test_load_config_rejects_removed_llm_api_key_env_key_with_fix(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "llm": {"model": "x", "api_key_env": "API_KEY"},
                "hyperpriors": {"context": {}},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ConfigValidationError,
        match="`llm.api_key_env` was removed",
    ):
        load_config_values(config_path, allow_missing=False)
