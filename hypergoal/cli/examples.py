"""`hypergoal examples ...` command handlers."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import importlib
import importlib.util
import json
import os
from pathlib import Path

from hypergoal.cli.common import (
    MISSING_DEPENDENCY,
    RUNTIME_ERROR,
    SUCCESS,
    VALIDATION_ERROR,
    CLIError,
)
from hypergoal.api.runtime.metadata import persist_run_config_metadata
from hypergoal.config.resolver import resolve_config, resolved_config_export_payload
from hypergoal.config.schema import CONFIG_SCHEMA_VERSION
from hypergoal.examples.registry import (
    ExampleSpec,
    get_example_spec,
    known_example_names,
    list_example_specs,
)
from hypergoal.examples.run_cli import (
    ENV_ENFORCE_SAFE_DELETE,
    ENV_OUTPUT_DIR_OVERRIDE,
    ENV_REPLACE_EXISTING,
    ENV_RUN_ROOT_OVERRIDE,
    parse_example_run_id,
    validate_safe_replace_target,
)
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsContextBudgetExceededError,
)


def register_examples_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `examples` command tree under top-level subparsers."""

    examples_parser = subparsers.add_parser(
        "examples",
        help="Discover and run curated first-party examples.",
    )
    examples_subparsers = examples_parser.add_subparsers(dest="examples_command")
    examples_subparsers.required = True

    list_parser = examples_subparsers.add_parser(
        "list", help="List supported examples."
    )
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(handler=handle_examples_list)

    info_parser = examples_subparsers.add_parser(
        "info", help="Show details for one example."
    )
    info_parser.add_argument("name", type=str)
    info_parser.add_argument("--json", action="store_true")
    info_parser.set_defaults(handler=handle_examples_info)

    run_parser = examples_subparsers.add_parser(
        "run", help="Execute one curated example."
    )
    run_parser.add_argument("name", type=str)
    run_parser.add_argument("--run-id", type=str, default=None)
    run_parser.add_argument("--run-root", type=str, default=None)
    run_parser.add_argument("--output-dir", type=str, default=None)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--replace-existing", action="store_true")
    run_parser.add_argument("--json", action="store_true")
    run_parser.add_argument(
        "example_args",
        nargs="*",
        help="Pass-through arguments for the example entrypoint (use `-- ...`).",
    )
    run_parser.set_defaults(handler=handle_examples_run)


def handle_examples_list(args: argparse.Namespace) -> int:
    """Handle `hypergoal examples list`."""

    specs = list_example_specs()
    if args.json:
        payload = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "items": [_list_item_payload(spec) for spec in specs],
        }
        _emit_json(payload)
        return SUCCESS

    for spec in specs:
        print(f"{spec.name}: {spec.description}")
    return SUCCESS


def handle_examples_info(args: argparse.Namespace) -> int:
    """Handle `hypergoal examples info <name>`."""

    spec = _resolve_example_spec_or_error(args.name)
    if args.json:
        payload = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "item": _info_item_payload(spec),
        }
        _emit_json(payload)
        return SUCCESS

    print(f"name: {spec.name}")
    print(f"description: {spec.description}")
    print(f"entry_module: {spec.entry_module}")
    print(f"supports_args_passthrough: {spec.supports_args_passthrough}")
    print(f"requires: {', '.join(spec.requires) if spec.requires else '(none)'}")
    if spec.install_hints:
        print("install_hints:")
        for hint in spec.install_hints:
            print(f"- {hint}")
    return SUCCESS


def handle_examples_run(args: argparse.Namespace) -> int:
    """Handle `hypergoal examples run <name> ...`."""

    if args.json and not args.dry_run:
        raise CLIError(
            "`--json` is only supported for `hypergoal examples run ... --dry-run`.",
            exit_code=VALIDATION_ERROR,
        )

    spec = _resolve_example_spec_or_error(args.name)
    passthrough_args = _normalize_passthrough_args(args.example_args)
    run_id = _resolve_run_id(default_run_id=spec.default_run_id, run_id=args.run_id)
    run_root = _resolve_run_root(
        run_id=run_id,
        run_root_arg=args.run_root,
        output_dir_arg=args.output_dir,
    )
    requested_help = _requested_help(passthrough_args)

    if args.dry_run:
        return _emit_dry_run(
            spec=spec,
            run_id=run_id,
            run_root=run_root,
            as_json=bool(args.json),
        )

    if not requested_help:
        missing_requirements = _missing_requirements(spec.requires)
        if missing_requirements:
            raise CLIError(
                _format_missing_requirements_message(
                    spec=spec,
                    missing_requirements=missing_requirements,
                ),
                exit_code=MISSING_DEPENDENCY,
            )
        _validate_run_root_preconditions(
            run_root=run_root,
            replace_existing=bool(args.replace_existing),
        )

    entry_argv = ["--run-id", run_id, *passthrough_args]
    env_overrides = {
        ENV_RUN_ROOT_OVERRIDE: str(run_root),
        ENV_OUTPUT_DIR_OVERRIDE: None,
        ENV_REPLACE_EXISTING: "1" if args.replace_existing else "0",
        ENV_ENFORCE_SAFE_DELETE: "1",
    }

    try:
        with _temporary_environment(env_overrides):
            entry_exit_code = _invoke_example_entry(spec=spec, argv=entry_argv)
    except (ModuleNotFoundError, ImportError) as exc:
        raise CLIError(
            _format_runtime_import_error(spec=spec, exc=exc),
            exit_code=MISSING_DEPENDENCY,
        ) from exc
    except CLIError:
        raise
    except HyperpriorsContextBudgetExceededError as exc:
        raise CLIError(
            _format_context_budget_failure_message(spec_name=spec.name, error=exc),
            exit_code=RUNTIME_ERROR,
        ) from exc
    except Exception as exc:
        raise CLIError(
            f"Example runtime failed for {spec.name!r}: {exc}",
            exit_code=RUNTIME_ERROR,
        ) from exc

    if entry_exit_code != SUCCESS:
        return entry_exit_code
    if requested_help:
        return SUCCESS

    run_config_path = run_root / "meta" / "run_config.json"
    if not run_config_path.exists():
        resolved = resolve_config(scope="all")
        external_config_payload = resolved_config_export_payload(resolved)
        persist_run_config_metadata(
            run_root=run_root,
            run_id=run_id,
            metadata={
                "external_config": external_config_payload,
                "example": {
                    "name": spec.name,
                    "entry_module": spec.entry_module,
                },
            },
        )

    print(f"Completed example {spec.name!r} at {run_root}")
    return SUCCESS


def _resolve_example_spec_or_error(name: str) -> ExampleSpec:
    spec = get_example_spec(name)
    if spec is not None:
        return spec

    known = ", ".join(known_example_names())
    raise CLIError(
        f"Unknown example {name!r}. Known examples: {known}",
        exit_code=VALIDATION_ERROR,
    )


def _format_context_budget_failure_message(
    *,
    spec_name: str,
    error: HyperpriorsContextBudgetExceededError,
) -> str:
    details = error.details
    prompt_chars = details.get("prompt_chars")
    effective_budget = details.get("effective_max_prompt_chars")
    stage = details.get("stage")
    generation = details.get("generation")
    system_prompt = details.get("system_prompt_full")
    user_prompt = details.get("user_prompt_full")
    system_prompt_path = details.get("system_prompt_full_path")
    user_prompt_path = details.get("user_prompt_full_path")

    lines = [f"Example runtime failed for {spec_name!r}: {error}"]
    lines.append(
        "Context budget diagnostics:"
        f" prompt_chars={prompt_chars}, effective_max_prompt_chars={effective_budget},"
        f" stage={stage!r}, generation={generation!r}."
    )
    if isinstance(system_prompt_path, str) and isinstance(user_prompt_path, str):
        lines.append(
            "Full prompts were persisted to artifacts:"
            f" system={system_prompt_path!r}, user={user_prompt_path!r}."
        )
    if isinstance(system_prompt, str):
        lines.append("Full system prompt follows:")
        lines.append(system_prompt)
    if isinstance(user_prompt, str):
        lines.append("Full user prompt follows:")
        lines.append(user_prompt)
    return "\n".join(lines)


def _resolve_run_id(*, default_run_id: str, run_id: str | None) -> str:
    argv = [] if run_id is None else ["--run-id", run_id]
    try:
        return parse_example_run_id(default_run_id=default_run_id, argv=argv)
    except ValueError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc


def _resolve_run_root(
    *,
    run_id: str,
    run_root_arg: str | None,
    output_dir_arg: str | None,
) -> Path:
    if run_root_arg is not None:
        candidate = Path(run_root_arg).expanduser()
        return candidate.resolve(strict=False)
    if output_dir_arg is not None:
        return (Path(output_dir_arg).expanduser() / run_id).resolve(strict=False)
    return (Path(".hypergoal") / "runs" / run_id).resolve(strict=False)


def _validate_run_root_preconditions(*, run_root: Path, replace_existing: bool) -> None:
    if not run_root.exists():
        return
    if not replace_existing:
        raise CLIError(
            f"Run root already exists: {run_root}. "
            "Use `--replace-existing` to overwrite it.",
            exit_code=VALIDATION_ERROR,
        )
    try:
        validate_safe_replace_target(run_root)
    except ValueError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc


def _requested_help(passthrough_args: Sequence[str]) -> bool:
    return "--help" in passthrough_args or "-h" in passthrough_args


def _normalize_passthrough_args(example_args: Sequence[str]) -> list[str]:
    disallowed_tokens = {"--run-id", "--run-name", "--run-root", "--output-dir"}
    for token in example_args:
        if token in disallowed_tokens:
            raise CLIError(
                f"Pass-through argument {token!r} is reserved by "
                "`hypergoal examples run`. Use top-level flags instead.",
                exit_code=VALIDATION_ERROR,
            )
    return list(example_args)


def _missing_requirements(requirements: Sequence[str]) -> list[str]:
    missing: list[str] = []
    for module_name in requirements:
        if importlib.util.find_spec(module_name) is None:
            missing.append(module_name)
    return missing


def _format_missing_requirements_message(
    *,
    spec: ExampleSpec,
    missing_requirements: Sequence[str],
) -> str:
    joined = ", ".join(missing_requirements)
    hints = "; ".join(spec.install_hints)
    return (
        f"Missing dependencies for example {spec.name!r}: {joined}. "
        f"Install hints: {hints}"
    )


def _format_runtime_import_error(*, spec: ExampleSpec, exc: Exception) -> str:
    hints = "; ".join(spec.install_hints)
    return (
        f"Example {spec.name!r} failed to import optional dependencies: {exc}. "
        f"Install hints: {hints}"
    )


def _invoke_example_entry(*, spec: ExampleSpec, argv: Sequence[str]) -> int:
    module = importlib.import_module(spec.entry_module)
    entry = getattr(module, spec.entry_callable, None)
    if not callable(entry):
        raise RuntimeError(
            f"Configured entry callable {spec.entry_callable!r} is not callable for "
            f"module {spec.entry_module!r}."
        )

    result = _call_entry(entry, argv=argv)
    return _normalize_entry_result(result)


def _call_entry(
    entry: Callable[[Sequence[str] | None], object],
    *,
    argv: Sequence[str],
) -> object:
    try:
        return entry(argv)
    except SystemExit as exc:
        return _exit_code_from_system_exit(exc)


def _exit_code_from_system_exit(exc: SystemExit) -> int:
    code = exc.code
    if isinstance(code, int):
        return code
    if code is None:
        return SUCCESS
    return 1


def _normalize_entry_result(result: object) -> int:
    if isinstance(result, int):
        return result
    if result is None:
        return SUCCESS
    try:
        return int(result)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Example entrypoint returned unsupported exit value {result!r}."
        ) from exc


def _emit_dry_run(
    *,
    spec: ExampleSpec,
    run_id: str,
    run_root: Path,
    as_json: bool,
) -> int:
    resolved = resolve_config(scope="all")
    external_config_payload = resolved_config_export_payload(resolved)
    config_payload = {
        "values": external_config_payload["values"],
        "origins": external_config_payload["origins"],
    }

    if as_json:
        payload = {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "run_id": run_id,
            "run_root": str(run_root),
            "example": {
                "name": spec.name,
                "entry_module": spec.entry_module,
            },
            "config": config_payload,
        }
        _emit_json(payload)
        return SUCCESS

    print(f"example: {spec.name}")
    print(f"run_id: {run_id}")
    print(f"run_root: {run_root}")
    print("config_origins:")
    origins_by_key = config_payload["origins"]
    if isinstance(origins_by_key, dict):
        for key in sorted(origins_by_key):
            print(f"- {key}: {origins_by_key[key]}")
    return SUCCESS


def _list_item_payload(spec: ExampleSpec) -> dict[str, object]:
    return {
        "name": spec.name,
        "description": spec.description,
        "entry_module": spec.entry_module,
        "requires": list(spec.requires),
        "supports_args_passthrough": bool(spec.supports_args_passthrough),
    }


def _info_item_payload(spec: ExampleSpec) -> dict[str, object]:
    payload = _list_item_payload(spec)
    payload["install_hints"] = list(spec.install_hints)
    return payload


def _emit_json(payload: Mapping[str, object]) -> None:
    print(json.dumps(payload, sort_keys=True))


@contextmanager
def _temporary_environment(overrides: Mapping[str, str | None]) -> Iterator[None]:
    previous_values: dict[str, str | None] = {
        key: os.environ.get(key) for key in overrides
    }
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
