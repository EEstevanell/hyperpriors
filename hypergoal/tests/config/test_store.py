"""Round-trip tests for persisted HyperGOAL config files."""

from __future__ import annotations

from pathlib import Path

import pytest

from hypergoal.config.schema import (
    allowed_container_paths,
    coerce_config_value,
    key_spec_for_key,
    known_config_keys,
)
from hypergoal.config.store import load_config_values, set_config_value


_SAMPLE_VALUES: dict[str, object] = {
    "llm.max_output_tokens": 1,
    "llm.reasoning_effort": "low",
}


def _sample_value(key: str) -> object:
    if key in _SAMPLE_VALUES:
        return _SAMPLE_VALUES[key]
    default = key_spec_for_key(key).default
    return "MY_KEY" if default is None else default


@pytest.mark.parametrize("key", known_config_keys())
def test_set_config_value_round_trips_through_load(tmp_path: Path, key: str) -> None:
    config_path = tmp_path / "config.json"
    value = _sample_value(key)

    set_config_value(path=config_path, key=key, value=value)
    loaded = load_config_values(config_path, allow_missing=False)

    assert loaded == {key: coerce_config_value(key, value)}


def test_allowed_container_paths_cover_every_key_parent() -> None:
    containers = allowed_container_paths()
    for key in known_config_keys():
        path = key_spec_for_key(key).path
        for depth in range(1, len(path)):
            assert ".".join(path[:depth]) in containers
