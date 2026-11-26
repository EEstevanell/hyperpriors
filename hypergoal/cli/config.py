"""`hypergoal config ...` command handlers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import getpass
import json
from pathlib import Path
import sys
from typing import Literal

from hypergoal.cli.common import (
    MISSING_DEPENDENCY,
    RUNTIME_ERROR,
    VALIDATION_ERROR,
    CLIError,
)
from hypergoal.config.paths import build_config_paths
from hypergoal.config.resolver import ResolutionScope, resolve_config
from hypergoal.config.schema import VIRTUAL_API_KEY, cli_config_keys
from hypergoal.config.schema import (
    CONFIG_SCHEMA_VERSION,
    ConfigValidationError,
    coerce_config_value,
)
from hypergoal.config.secrets import (
    DEFAULT_LLM_API_KEY_SECRET_NAME,
    SecretBackendRuntimeError,
    SecretBackendUnavailableError,
    set_secret,
)
from hypergoal.config.store import (
    initialize_config_file,
    load_config_values,
    set_config_value,
    unset_config_key,
)

_ScopeArg = Literal["user", "project"]
_CLI_CONFIG_KEYS = set(cli_config_keys())
_KNOWN_KEYS_HINT = ", ".join(sorted(_CLI_CONFIG_KEYS))


def register_config_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `config` command tree under top-level subparsers."""

    config_parser = subparsers.add_parser(
        "config", help="Manage project/user configuration."
    )
    config_subparsers = config_parser.add_subparsers(dest="config_command")
    config_subparsers.required = True

    path_parser = config_subparsers.add_parser(
        "path", help="Print config file locations."
    )
    path_parser.set_defaults(handler=handle_config_path)

    get_parser = config_subparsers.add_parser("get", help="Read one config key.")
    get_parser.add_argument("key", type=str)
    get_parser.add_argument("--resolved", action="store_true")
    get_parser.add_argument("--origins", action="store_true")
    get_parser.add_argument("--scope", choices=("user", "project"), default=None)
    get_parser.add_argument("--json", action="store_true")
    get_parser.set_defaults(handler=handle_config_get)

    set_parser = config_subparsers.add_parser("set", help="Write one config key.")
    set_parser.add_argument("key", type=str)
    set_parser.add_argument("value", nargs="?", type=str)
    set_parser.add_argument("--scope", choices=("user", "project"), default="user")
    set_parser.add_argument("--value-json", action="store_true")
    set_parser.add_argument(
        "--secret-target",
        choices=("keyring", "env"),
        default=None,
        help="Routing target for protected secret keys.",
    )
    set_parser.add_argument(
        "--env-var",
        type=str,
        default=None,
        help="Environment variable name when --secret-target env is used.",
    )
    set_parser.set_defaults(handler=handle_config_set)

    list_parser = config_subparsers.add_parser("list", help="List config keys.")
    list_parser.add_argument("--resolved", action="store_true")
    list_parser.add_argument("--origins", action="store_true")
    list_parser.add_argument("--scope", choices=("user", "project"), default=None)
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(handler=handle_config_list)

    init_parser = config_subparsers.add_parser(
        "init", help="Create empty config file if missing."
    )
    init_parser.add_argument("--scope", choices=("user", "project"), default="user")
    init_parser.set_defaults(handler=handle_config_init)


def handle_config_path(_: argparse.Namespace) -> int:
    """Handle `hypergoal config path`."""

    paths = build_config_paths()
    project = (
        str(paths.project_config_path)
        if paths.project_config_path is not None
        else "unavailable (no project root found)"
    )
    print(f"user: {paths.user_config_path}")
    print(f"project: {project}")
    return 0


def handle_config_get(args: argparse.Namespace) -> int:
    """Handle `hypergoal config get ...`."""

    _validate_origins_flag(resolved=args.resolved, origins=args.origins)
    key = _validate_cli_key(args.key)

    if args.resolved:
        scope = _resolved_scope_from_arg(args.scope)
        resolved = _resolve_or_cli_error(scope=scope)
        entry = resolved.entries[key]
        if args.json and args.origins:
            _emit_json(
                {
                    "schema_version": CONFIG_SCHEMA_VERSION,
                    "key": key,
                    "value": entry.value,
                    "origin": entry.origin,
                    "is_secret_reference": bool(entry.is_secret_reference),
                }
            )
            return 0
        if args.json:
            _emit_json(
                {
                    "schema_version": CONFIG_SCHEMA_VERSION,
                    "key": key,
                    "value": entry.value,
                }
            )
            return 0
        if args.origins:
            print(f"{key}={_render_value(entry.value)} (origin={entry.origin})")
            return 0
        print(_render_value(entry.value))
        return 0

    if key == VIRTUAL_API_KEY:
        raise CLIError(
            f"{VIRTUAL_API_KEY!r} is virtual and requires `--resolved`. "
            f"Fix: hypergoal config get {VIRTUAL_API_KEY} --resolved --origins",
            exit_code=VALIDATION_ERROR,
        )

    scope = _raw_scope_from_arg(args.scope)
    values = _load_scope_values(scope=scope)
    if key not in values:
        raise CLIError(
            f"Config key {key!r} is not set in {scope} scope. "
            f"Fix: hypergoal config set {key} <value> --scope {scope}",
            exit_code=VALIDATION_ERROR,
        )

    if args.json:
        _emit_json(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "key": key,
                "value": values[key],
            }
        )
        return 0

    print(_render_value(values[key]))
    return 0


def handle_config_set(args: argparse.Namespace) -> int:
    """Handle `hypergoal config set ...`."""

    scope: _ScopeArg = args.scope
    target_path = _scope_config_path(scope=scope)
    key = _validate_cli_key(args.key)

    if key == VIRTUAL_API_KEY:
        return _handle_set_virtual_api_key(
            scope=scope,
            target_path=target_path,
            value_arg=args.value,
            secret_target=args.secret_target,
            env_var=args.env_var,
            value_json=args.value_json,
        )

    if args.secret_target is not None or args.env_var is not None:
        raise CLIError(
            "`--secret-target` and `--env-var` are only supported for "
            f"`{VIRTUAL_API_KEY}`.",
            exit_code=VALIDATION_ERROR,
        )

    if args.value is None:
        raise CLIError(
            f"Missing value for {key!r}. "
            f"Fix: hypergoal config set {key} <value> --scope {scope}",
            exit_code=VALIDATION_ERROR,
        )

    raw_value: object = args.value
    if args.value_json:
        try:
            raw_value = json.loads(args.value)
        except json.JSONDecodeError as exc:
            raise CLIError(
                f"Invalid JSON for --value-json: {exc.msg}. "
                f"Fix: hypergoal config set {key} '<valid-json>' --value-json --scope {scope}",
                exit_code=VALIDATION_ERROR,
            ) from exc

    try:
        typed = coerce_config_value(key, raw_value)
        set_config_value(path=target_path, key=key, value=typed)
    except ConfigValidationError as exc:
        raise CLIError(
            f"Invalid value for {key!r}: {exc} "
            f"Fix: hypergoal config set {key} <value> --scope {scope}",
            exit_code=VALIDATION_ERROR,
        ) from exc

    print(f"Set {key} in {scope} config: {target_path}")
    return 0


def handle_config_list(args: argparse.Namespace) -> int:
    """Handle `hypergoal config list ...`."""

    _validate_origins_flag(resolved=args.resolved, origins=args.origins)

    if args.resolved:
        scope = _resolved_scope_from_arg(args.scope)
        resolved = _resolve_or_cli_error(scope=scope)
        entries = [resolved.entries[key] for key in sorted(resolved.entries)]
        if args.json and args.origins:
            _emit_json(
                {
                    "schema_version": CONFIG_SCHEMA_VERSION,
                    "items": [
                        {
                            "key": entry.key,
                            "value": entry.value,
                            "origin": entry.origin,
                            "is_secret_reference": bool(entry.is_secret_reference),
                        }
                        for entry in entries
                    ],
                }
            )
            return 0
        if args.json:
            _emit_json(
                {
                    "schema_version": CONFIG_SCHEMA_VERSION,
                    "items": [
                        {"key": entry.key, "value": entry.value} for entry in entries
                    ],
                }
            )
            return 0
        for entry in entries:
            if args.origins:
                print(
                    f"{entry.key}={_render_value(entry.value)} (origin={entry.origin})"
                )
            else:
                print(f"{entry.key}={_render_value(entry.value)}")
        return 0

    scope = _raw_scope_from_arg(args.scope)
    values = _load_scope_values(scope=scope)
    items = [(key, values[key]) for key in sorted(values)]
    if args.json:
        _emit_json(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "items": [{"key": key, "value": value} for key, value in items],
            }
        )
        return 0
    for key, value in items:
        print(f"{key}={_render_value(value)}")
    return 0


def handle_config_init(args: argparse.Namespace) -> int:
    """Handle `hypergoal config init ...`."""

    scope: _ScopeArg = args.scope
    path = _scope_config_path(scope=scope)
    initialize_config_file(path)
    print(f"Initialized {scope} config: {path}")
    return 0


def _validate_origins_flag(*, resolved: bool, origins: bool) -> None:
    if origins and not resolved:
        raise CLIError(
            "`--origins` requires `--resolved`.",
            exit_code=VALIDATION_ERROR,
        )


def _resolve_or_cli_error(*, scope: ResolutionScope) -> object:
    try:
        return resolve_config(scope=scope)
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc


def _resolved_scope_from_arg(scope: str | None) -> ResolutionScope:
    if scope is None:
        return "all"
    if scope == "user":
        return "user"
    return "project"


def _raw_scope_from_arg(scope: str | None) -> _ScopeArg:
    if scope is None:
        return "user"
    return scope


def _scope_config_path(*, scope: _ScopeArg) -> Path:
    paths = build_config_paths()
    if scope == "user":
        return paths.user_config_path

    if paths.project_config_path is None:
        raise CLIError(
            "Project config scope requested but no project root was found. "
            "Run from a project directory containing `pyproject.toml` or `.hypergoal/`.",
            exit_code=VALIDATION_ERROR,
        )
    return paths.project_config_path


def _load_scope_values(*, scope: _ScopeArg) -> Mapping[str, object]:
    path = _scope_config_path(scope=scope)
    try:
        return load_config_values(path, allow_missing=True)
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc


def _render_value(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _emit_json(payload: Mapping[str, object] | Sequence[Mapping[str, object]]) -> None:
    print(json.dumps(payload, sort_keys=True))


def _handle_set_virtual_api_key(
    *,
    scope: _ScopeArg,
    target_path: Path,
    value_arg: str | None,
    secret_target: str | None,
    env_var: str | None,
    value_json: bool,
) -> int:
    if value_json:
        raise CLIError(
            f"`--value-json` is not supported for `{VIRTUAL_API_KEY}`. "
            f"Fix: hypergoal config set {VIRTUAL_API_KEY} --secret-target env --env-var <ENV_VAR>",
            exit_code=VALIDATION_ERROR,
        )

    if value_arg is not None:
        raise CLIError(
            f"`{VIRTUAL_API_KEY}` does not accept secret values as command arguments. "
            f"Fix: hypergoal config set {VIRTUAL_API_KEY} --secret-target keyring "
            "(reads secret from prompt/stdin) or "
            f"hypergoal config set {VIRTUAL_API_KEY} --secret-target env --env-var <ENV_VAR>",
            exit_code=VALIDATION_ERROR,
        )

    chosen_target = secret_target
    if chosen_target is None:
        if _is_interactive_tty():
            chosen_target = "keyring"
        else:
            raise CLIError(
                f"`{VIRTUAL_API_KEY}` requires explicit routing in non-interactive mode. "
                f"Fix: hypergoal config set {VIRTUAL_API_KEY} "
                "--secret-target env --env-var <NAME> "
                f"or hypergoal config set {VIRTUAL_API_KEY} --secret-target keyring "
                "(with secret piped on stdin).",
                exit_code=VALIDATION_ERROR,
            )

    if chosen_target == "env":
        return _set_virtual_api_key_env_reference(
            scope=scope,
            target_path=target_path,
            env_var=env_var,
        )

    secret_value = _read_secret_from_input()
    if not secret_value:
        raise CLIError(
            f"No secret value was provided for `{VIRTUAL_API_KEY}`. "
            f"Fix: hypergoal config set {VIRTUAL_API_KEY} --secret-target keyring "
            "(then paste the value at prompt) or pipe via stdin.",
            exit_code=VALIDATION_ERROR,
        )

    return _set_virtual_api_key_keyring_reference(
        scope=scope,
        target_path=target_path,
        secret_value=secret_value,
    )


def _set_virtual_api_key_env_reference(
    *,
    scope: _ScopeArg,
    target_path: Path,
    env_var: str | None,
) -> int:
    if env_var is None:
        raise CLIError(
            "`--env-var` is required when `--secret-target env` is used. "
            f"Fix: hypergoal config set {VIRTUAL_API_KEY} --secret-target env --env-var API_KEY",
            exit_code=VALIDATION_ERROR,
        )

    candidate = env_var.strip()
    if not candidate:
        raise CLIError(
            "`--env-var` must be a non-empty environment variable name. "
            "Fix: --env-var API_KEY",
            exit_code=VALIDATION_ERROR,
        )

    try:
        typed_env_vars = coerce_config_value("llm.api_key_envs", [candidate])
        set_config_value(path=target_path, key="llm.api_key_envs", value=typed_env_vars)
        unset_config_key(path=target_path, key="llm.api_key_keyring")
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    print(
        f"Set {VIRTUAL_API_KEY} reference to env pool {typed_env_vars!r} in {scope} "
        f"config: {target_path}"
    )
    print(f"Export {candidate!r} in your shell/CI environment.")
    return 0


def _set_virtual_api_key_keyring_reference(
    *,
    scope: _ScopeArg,
    target_path: Path,
    secret_value: str,
) -> int:
    secret_name = DEFAULT_LLM_API_KEY_SECRET_NAME

    try:
        set_secret(secret_name, secret_value)
    except SecretBackendUnavailableError as exc:
        raise CLIError(str(exc), exit_code=MISSING_DEPENDENCY) from exc
    except SecretBackendRuntimeError as exc:
        raise CLIError(str(exc), exit_code=RUNTIME_ERROR) from exc

    try:
        set_config_value(
            path=target_path,
            key="llm.api_key_keyring",
            value=secret_name,
        )
        unset_config_key(path=target_path, key="llm.api_key_envs")
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    print(
        f"Stored {VIRTUAL_API_KEY} in keyring and set key reference {secret_name!r} "
        f"in {scope} config: {target_path}"
    )
    return 0


def _is_interactive_tty() -> bool:
    return bool(
        sys.stdin
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
        and sys.stderr
        and hasattr(sys.stderr, "isatty")
        and sys.stderr.isatty()
    )


def _read_secret_from_input() -> str:
    if sys.stdin is not None and not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return getpass.getpass("Secret value: ").strip()


def _validate_cli_key(key: str) -> str:
    if key in _CLI_CONFIG_KEYS:
        return key
    raise CLIError(
        f"Unknown config key {key!r}. Known keys: {_KNOWN_KEYS_HINT}. "
        "Fix: hypergoal config list --resolved --origins",
        exit_code=VALIDATION_ERROR,
    )
