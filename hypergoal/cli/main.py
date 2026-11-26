"""Top-level `hypergoal` CLI entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys
from typing import Callable

from hypergoal.cli.common import INTERNAL_ERROR, USAGE, VALIDATION_ERROR, CLIError
from hypergoal.cli.config import register_config_commands
from hypergoal.cli.experiments import register_experiments_commands
from hypergoal.cli.examples import register_examples_commands
from hypergoal.cli.secrets import register_secrets_commands
from hypergoal.cli.slurm import register_slurm_commands
from hypergoal.config.schema import ConfigValidationError


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser."""

    parser = argparse.ArgumentParser(prog="hypergoal")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.required = True

    register_config_commands(subparsers)
    register_secrets_commands(subparsers)
    register_experiments_commands(subparsers)
    register_examples_commands(subparsers)
    register_slurm_commands(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint with deterministic exit-code mapping."""

    parser = build_parser()
    raw_argv: Sequence[str] = sys.argv[1:] if argv is None else list(argv)
    missing_example_name_error = _missing_examples_run_name(raw_argv)
    if missing_example_name_error is not None:
        print(missing_example_name_error, file=sys.stderr)
        return VALIDATION_ERROR

    normalized_argv, passthrough = _split_examples_run_passthrough(raw_argv)

    try:
        args = parser.parse_args(normalized_argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else USAGE
        return int(code)

    if passthrough and hasattr(args, "example_args"):
        existing = list(getattr(args, "example_args", []) or [])
        setattr(args, "example_args", existing + passthrough)

    handler = _resolve_handler(args, parser)
    if handler is None:
        return USAGE

    try:
        return int(handler(args))
    except CLIError as exc:
        print(exc.message, file=sys.stderr)
        return int(exc.exit_code)
    except ConfigValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 10
    except Exception as exc:
        print(f"Internal error: {exc}", file=sys.stderr)
        return INTERNAL_ERROR


def _resolve_handler(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> Callable[[argparse.Namespace], int] | None:
    handler = getattr(args, "handler", None)
    if handler is not None:
        return handler
    parser.print_help()
    return None


def _split_examples_run_passthrough(
    argv: Sequence[str],
) -> tuple[Sequence[str], list[str]]:
    """Extract `-- <args...>` passthrough for `hypergoal examples run`.

    Argparse does not reliably accept `--` after a positional subcommand
    (e.g. `hypergoal examples run <name> --dry-run -- --help`). We keep the
    stable contract by splitting the raw argv and re-attaching passthrough
    tokens after parsing.
    """

    argv_list = list(argv)
    if len(argv_list) < 2:
        return argv, []
    if argv_list[0] != "examples" or argv_list[1] != "run":
        return argv, []
    if "--" not in argv_list:
        return argv, []

    marker_index = argv_list.index("--")
    return argv_list[:marker_index], argv_list[marker_index + 1 :]


def _missing_examples_run_name(argv: Sequence[str]) -> str | None:
    """Return an error message when `examples run` is missing its required name."""

    argv_list = list(argv)
    if len(argv_list) < 2:
        return None
    if argv_list[0] != "examples" or argv_list[1] != "run":
        return None

    if len(argv_list) == 2:
        return (
            "Missing example name for `hypergoal examples run`. "
            "Try `hypergoal examples list`."
        )

    third = argv_list[2]
    if third == "--" or third.startswith("-"):
        return (
            "Missing example name for `hypergoal examples run`. "
            "Try `hypergoal examples list`."
        )
    return None


if __name__ == "__main__":
    raise SystemExit(main())
