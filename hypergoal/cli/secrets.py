"""`hypergoal secrets ...` command handlers."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys

from hypergoal.cli.common import (
    MISSING_DEPENDENCY,
    RUNTIME_ERROR,
    VALIDATION_ERROR,
    CLIError,
)
from hypergoal.config.resolver import resolve_config
from hypergoal.config.schema import CONFIG_SCHEMA_VERSION
from hypergoal.config.secrets import (
    SecretBackendRuntimeError,
    SecretBackendUnavailableError,
    describe_secret_backend,
    get_secret,
    set_secret,
    unset_secret,
    validate_secret_name,
)


def register_secrets_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `secrets` command tree under top-level subparsers."""

    secrets_parser = subparsers.add_parser(
        "secrets",
        help="Manage secret values through optional keyring backends.",
    )
    secrets_subparsers = secrets_parser.add_subparsers(dest="secrets_command")
    secrets_subparsers.required = True

    set_parser = secrets_subparsers.add_parser("set", help="Store one secret value.")
    set_parser.add_argument("name", type=str)
    set_parser.set_defaults(handler=handle_secrets_set)

    import_parser = secrets_subparsers.add_parser(
        "import-env",
        help="Store one secret from an environment variable.",
    )
    import_parser.add_argument("name", type=str)
    import_parser.add_argument("env_var", type=str)
    import_parser.set_defaults(handler=handle_secrets_import_env)

    unset_parser = secrets_subparsers.add_parser("unset", help="Delete one secret.")
    unset_parser.add_argument("name", type=str)
    unset_parser.set_defaults(handler=handle_secrets_unset)

    status_parser = secrets_subparsers.add_parser(
        "status", help="Check secret readiness."
    )
    status_parser.add_argument("--json", action="store_true")
    status_parser.set_defaults(handler=handle_secrets_status)


def handle_secrets_set(args: argparse.Namespace) -> int:
    """Handle `hypergoal secrets set <name>`."""

    name = _validated_name(args.name)
    secret_value = _read_secret_from_input()
    if not secret_value:
        raise CLIError("Secret value must be non-empty.", exit_code=VALIDATION_ERROR)

    try:
        set_secret(name, secret_value)
    except SecretBackendUnavailableError as exc:
        raise CLIError(str(exc), exit_code=MISSING_DEPENDENCY) from exc
    except (SecretBackendRuntimeError, ValueError) as exc:
        raise CLIError(str(exc), exit_code=RUNTIME_ERROR) from exc

    print(f"Stored secret {name!r} in keyring.")
    return 0


def handle_secrets_import_env(args: argparse.Namespace) -> int:
    """Handle `hypergoal secrets import-env <name> <ENV_VAR>`."""

    name = _validated_name(args.name)
    env_var = args.env_var.strip()
    if not env_var:
        raise CLIError("ENV_VAR must be non-empty.", exit_code=VALIDATION_ERROR)

    env_value = os.environ.get(env_var)
    if env_value is None or not env_value.strip():
        raise CLIError(
            f"Environment variable {env_var!r} is not set or is empty.",
            exit_code=VALIDATION_ERROR,
        )

    try:
        set_secret(name, env_value)
    except SecretBackendUnavailableError as exc:
        raise CLIError(str(exc), exit_code=MISSING_DEPENDENCY) from exc
    except (SecretBackendRuntimeError, ValueError) as exc:
        raise CLIError(str(exc), exit_code=RUNTIME_ERROR) from exc

    print(f"Imported secret {name!r} from environment variable {env_var!r}.")
    return 0


def handle_secrets_unset(args: argparse.Namespace) -> int:
    """Handle `hypergoal secrets unset <name>`."""

    name = _validated_name(args.name)
    try:
        existed = unset_secret(name)
    except SecretBackendUnavailableError as exc:
        raise CLIError(str(exc), exit_code=MISSING_DEPENDENCY) from exc
    except (SecretBackendRuntimeError, ValueError) as exc:
        raise CLIError(str(exc), exit_code=RUNTIME_ERROR) from exc

    if existed:
        print(f"Removed secret {name!r} from keyring.")
    else:
        print(f"Secret {name!r} was not present in keyring.")
    return 0


def handle_secrets_status(args: argparse.Namespace) -> int:
    """Handle `hypergoal secrets status`."""

    resolved = resolve_config(scope="all")
    api_key_env_names = resolved.entries["llm.api_key_envs"].value
    api_key_keyring_name = resolved.entries["llm.api_key_keyring"].value

    env_resolvable = False
    if isinstance(api_key_env_names, list):
        env_resolvable = len(api_key_env_names) > 0 and all(
            bool(os.environ.get(env_name, "").strip()) for env_name in api_key_env_names
        )

    backend = describe_secret_backend()
    keyring_resolvable = False
    keyring_lookup_required = isinstance(api_key_keyring_name, str)
    if keyring_lookup_required and backend.keyring_available:
        try:
            keyring_secret = get_secret(api_key_keyring_name)
            keyring_resolvable = bool(keyring_secret and keyring_secret.strip())
        except (SecretBackendRuntimeError, ValueError) as exc:
            raise CLIError(str(exc), exit_code=RUNTIME_ERROR) from exc

    configured = isinstance(api_key_env_names, list) or isinstance(
        api_key_keyring_name, str
    )
    resolvable = env_resolvable or keyring_resolvable
    source = "none"
    if env_resolvable:
        source = "env"
    elif keyring_resolvable:
        source = "keyring"

    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "backend": {
            "keyring_available": bool(backend.keyring_available),
            "provider": backend.provider,
        },
        "items": [
            {
                "name": "llm.api_key",
                "configured": bool(configured),
                "resolvable": bool(resolvable),
                "source": source,
            }
        ],
    }

    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(
            "llm.api_key "
            f"configured={configured} resolvable={resolvable} source={source}"
        )
        print(
            "backend "
            f"keyring_available={backend.keyring_available} provider={backend.provider}"
        )

    if keyring_lookup_required and not backend.keyring_available and not env_resolvable:
        raise CLIError(
            "Keyring-backed secret reference is configured but keyring is unavailable.",
            exit_code=MISSING_DEPENDENCY,
        )
    if not resolvable:
        raise CLIError(
            "Required LLM secret reference is missing or unresolved "
            "(configure `llm.api_key_envs` or `llm.api_key_keyring`).",
            exit_code=VALIDATION_ERROR,
        )
    return 0


def _validated_name(name: str) -> str:
    try:
        return validate_secret_name(name)
    except ValueError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc


def _read_secret_from_input() -> str:
    if sys.stdin is not None and not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return getpass.getpass("Secret value: ").strip()
