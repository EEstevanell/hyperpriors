from __future__ import annotations

import importlib

import pytest

import hypergoal.config.secrets as config_secrets
from hypergoal.config.secrets import SecretBackendUnavailableError


class _FailBackend:
    priority = 0.0


_FailBackend.__module__ = "keyring.backends.fail"


class _FakeKeyringModule:
    def get_keyring(self) -> object:
        return _FailBackend()

    def get_password(self, service_name: str, username: str) -> str | None:
        _ = service_name, username
        return None

    def set_password(self, service_name: str, username: str, password: str) -> None:
        _ = service_name, username, password

    def delete_password(self, service_name: str, username: str) -> None:
        _ = service_name, username


def test_describe_secret_backend_reports_unavailable_for_unusable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib, "import_module", lambda _: _FakeKeyringModule())
    info = config_secrets.describe_secret_backend()
    assert info.keyring_available is False
    assert info.provider is None


def test_set_secret_raises_unavailable_for_unusable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib, "import_module", lambda _: _FakeKeyringModule())
    with pytest.raises(SecretBackendUnavailableError):
        config_secrets.set_secret("llm.api.key", "secret-value")
