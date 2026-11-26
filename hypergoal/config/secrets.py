"""Optional keyring-backed secret storage helpers."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import re
from types import ModuleType
from typing import Protocol, cast

_SECRET_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_SERVICE_NAME = "hypergoal"
DEFAULT_LLM_API_KEY_SECRET_NAME = "hypergoal.llm.api_key"


class SecretBackendUnavailableError(RuntimeError):
    """Raised when secret operations require keyring but it is unavailable."""


class SecretBackendRuntimeError(RuntimeError):
    """Raised when keyring is available but an operation fails."""


@dataclass(frozen=True, slots=True)
class SecretBackendInfo:
    """Reported capability metadata for secret backend status output."""

    keyring_available: bool
    provider: str | None


class _KeyringProtocol(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None:
        """Read one password."""

    def set_password(self, service_name: str, username: str, password: str) -> None:
        """Set one password."""

    def delete_password(self, service_name: str, username: str) -> None:
        """Delete one password."""

    def get_keyring(self) -> object:
        """Return backend keyring object."""


def validate_secret_name(name: str) -> str:
    """Validate a stable secret identifier used in keyring storage."""

    candidate = name.strip()
    if not candidate:
        raise ValueError("Secret name must be a non-empty string.")
    if not _SECRET_NAME_PATTERN.fullmatch(candidate):
        raise ValueError(
            "Secret name must match `[A-Za-z0-9_.-]+` (no spaces or separators)."
        )
    return candidate


def describe_secret_backend() -> SecretBackendInfo:
    """Report keyring availability/provider for status diagnostics."""

    keyring = _load_keyring(require_backend=False)
    if keyring is None:
        return SecretBackendInfo(keyring_available=False, provider=None)
    provider = _backend_provider_name(keyring)
    if provider is None:
        return SecretBackendInfo(keyring_available=False, provider=None)
    return SecretBackendInfo(keyring_available=True, provider=provider)


def get_secret(name: str) -> str | None:
    """Get one keyring secret by stable name."""

    normalized = validate_secret_name(name)
    keyring = _load_keyring(require_backend=True)
    assert keyring is not None
    try:
        return keyring.get_password(_SERVICE_NAME, normalized)
    except Exception as exc:
        raise SecretBackendRuntimeError(
            f"Failed to read secret {normalized!r} from keyring."
        ) from exc


def set_secret(name: str, value: str) -> None:
    """Set one keyring secret by stable name."""

    normalized = validate_secret_name(name)
    secret = value.strip()
    if not secret:
        raise ValueError("Secret value must be non-empty.")

    keyring = _load_keyring(require_backend=True)
    assert keyring is not None
    try:
        keyring.set_password(_SERVICE_NAME, normalized, secret)
    except Exception as exc:
        raise SecretBackendRuntimeError(
            f"Failed to store secret {normalized!r} in keyring."
        ) from exc


def unset_secret(name: str) -> bool:
    """Unset one keyring secret by stable name."""

    normalized = validate_secret_name(name)
    keyring = _load_keyring(require_backend=True)
    assert keyring is not None

    existing = get_secret(normalized)
    if existing is None:
        return False

    try:
        keyring.delete_password(_SERVICE_NAME, normalized)
    except Exception as exc:
        raise SecretBackendRuntimeError(
            f"Failed to delete secret {normalized!r} from keyring."
        ) from exc
    return True


def _load_keyring(*, require_backend: bool) -> _KeyringProtocol | None:
    module: ModuleType | None = None
    try:
        module = importlib.import_module("keyring")
    except ImportError:
        if require_backend:
            raise SecretBackendUnavailableError(
                "Keyring backend is unavailable. Install optional secrets support "
                "(for example `pip install 'hypergoal[secrets]'`)."
            ) from None
        return None

    keyring = cast(_KeyringProtocol, module)
    backend = _backend_or_none(keyring)
    if not _backend_is_usable(backend):
        if require_backend:
            raise SecretBackendUnavailableError(
                "Keyring backend is unavailable or unusable. Install optional secrets "
                "support and a system keyring backend "
                "(for example `pip install 'hypergoal[secrets]'`)."
            ) from None
        return None

    return keyring


def _backend_provider_name(keyring: _KeyringProtocol) -> str | None:
    backend = _backend_or_none(keyring)
    if backend is None:
        return None
    return type(backend).__name__


def _backend_or_none(keyring: _KeyringProtocol) -> object | None:
    try:
        return keyring.get_keyring()
    except Exception:
        return None


def _backend_is_usable(backend: object | None) -> bool:
    if backend is None:
        return False

    backend_type = type(backend)
    module_name = backend_type.__module__.lower()
    class_name = backend_type.__name__.lower()
    if "fail" in module_name or "fail" in class_name:
        return False
    if "null" in class_name:
        return False

    priority = _backend_priority(backend)
    if priority is not None and priority <= 0:
        return False
    return True


def _backend_priority(backend: object) -> float | None:
    try:
        type_priority = getattr(type(backend), "priority", None)
    except Exception:
        type_priority = None
    try:
        instance_priority = getattr(backend, "priority", None)
    except Exception:
        instance_priority = None

    for candidate in (type_priority, instance_priority):
        if candidate is None:
            continue
        try:
            return float(candidate)
        except (TypeError, ValueError):
            continue
    return None
