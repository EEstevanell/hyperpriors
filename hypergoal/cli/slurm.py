"""`hypergoal slurm ...` command handlers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from hypergoal.cli.common import RUNTIME_ERROR, SUCCESS, VALIDATION_ERROR, CLIError
from hypergoal.config.resolver import resolve_config
from hypergoal.config.schema import CONFIG_SCHEMA_VERSION, ConfigValidationError
from hypergoal.slurm.conda import CondaPreflightError, validate_conda_execution
from hypergoal.slurm.models import SlurmSettings
from hypergoal.slurm.profile_store import SlurmProfileStoreError, load_user_profiles
from hypergoal.slurm.resolver import (
    SlurmResolutionError,
    resolve_slurm_settings,
)
from hypergoal.slurm.run_artifacts import (
    append_event,
    create_run_dir,
    validate_run_id,
    write_submission_manifest,
)
from hypergoal.slurm.sbatch import (
    SbatchRuntimeError,
    build_sbatch_command,
    submit_sbatch,
)
from hypergoal.slurm.submit_ops import (
    PreparedSlurmSubmit,
    SlurmSubmitRequest,
    execute_slurm_submit,
    expand_stream_templates,
    prepare_slurm_submit,
    resolve_stream_paths,
)
from hypergoal.slurm.scheduler import (
    SchedulerRuntimeError,
    cancel_job,
    get_job_status,
    watch_job_status,
)


@dataclass(frozen=True, slots=True)
class _ExecutedSubmit:
    """Typed submit result used to write manifests and CLI output."""

    job_id: str
    manifest_payload: dict[str, object]


_RENDER_RUN_ID_PREVIEW = "slurm-render"


def register_slurm_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `slurm` command tree under top-level subparsers."""

    slurm_parser = subparsers.add_parser("slurm", help="Run SLURM operations.")
    slurm_subparsers = slurm_parser.add_subparsers(dest="slurm_command")
    slurm_subparsers.required = True

    profiles_parser = slurm_subparsers.add_parser(
        "profiles", help="List available layered SLURM profiles."
    )
    profiles_subparsers = profiles_parser.add_subparsers(dest="slurm_profiles_command")
    profiles_subparsers.required = True

    profiles_list_parser = profiles_subparsers.add_parser(
        "list", help="List base and user SLURM profiles."
    )
    profiles_list_parser.add_argument("--profile-dir", type=str, default=None)
    profiles_list_parser.add_argument("--json", action="store_true")
    profiles_list_parser.set_defaults(handler=handle_slurm_profiles_list)

    validate_parser = slurm_subparsers.add_parser(
        "validate", help="Validate resolved SLURM profile settings."
    )
    validate_parser.add_argument("--profile", type=str, default=None)
    validate_parser.add_argument("--profile-dir", type=str, default=None)
    validate_parser.add_argument("--json", action="store_true")
    _add_override_arguments(validate_parser)
    validate_parser.set_defaults(handler=handle_slurm_validate)

    render_parser = slurm_subparsers.add_parser(
        "render", help="Render `sbatch` tokens without submitting."
    )
    render_parser.add_argument("--profile", type=str, default=None)
    render_parser.add_argument("--profile-dir", type=str, default=None)
    _add_override_arguments(render_parser)
    render_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Payload command to execute (use `-- <command ...>`).",
    )
    render_parser.set_defaults(handler=handle_slurm_render)

    submit_parser = slurm_subparsers.add_parser(
        "submit", help="Submit one SLURM job with conda preflight checks."
    )
    submit_parser.add_argument("--profile", type=str, default=None)
    submit_parser.add_argument("--profile-dir", type=str, default=None)
    submit_parser.add_argument("--run-id", type=str, default=None)
    _add_override_arguments(submit_parser)
    submit_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Payload command to execute (use `-- <command ...>`).",
    )
    submit_parser.set_defaults(handler=handle_slurm_submit)

    status_parser = slurm_subparsers.add_parser(
        "status", help="Inspect one SLURM job status."
    )
    status_parser.add_argument("--job-id", type=str, required=True)
    status_parser.add_argument("--run-id", type=str, default=None)
    status_parser.add_argument("--watch", action="store_true")
    status_parser.add_argument("--interval-s", type=int, default=None)
    status_parser.add_argument("--json", action="store_true")
    status_parser.set_defaults(handler=handle_slurm_status)

    cancel_parser = slurm_subparsers.add_parser(
        "cancel", help="Cancel one SLURM job id."
    )
    cancel_parser.add_argument("--job-id", type=str, required=True)
    cancel_parser.add_argument("--run-id", type=str, default=None)
    cancel_parser.add_argument("--signal", type=str, default=None)
    cancel_parser.add_argument("--json", action="store_true")
    cancel_parser.set_defaults(handler=handle_slurm_cancel)

    logs_parser = slurm_subparsers.add_parser(
        "logs", help="Read submitted run logs from submission manifest."
    )
    logs_parser.add_argument("--run-id", type=str, required=True)
    logs_parser.add_argument(
        "--stream",
        choices=("out", "err", "both"),
        default="both",
    )
    logs_parser.add_argument("--follow", action="store_true")
    logs_parser.set_defaults(handler=handle_slurm_logs)


def handle_slurm_profiles_list(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm profiles list`."""

    _, profile_dir = _resolve_profile_selection(
        profile_name_arg=None,
        profile_dir_arg=args.profile_dir,
    )

    try:
        profiles = load_user_profiles(profile_dir)
    except SlurmProfileStoreError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    names = sorted(profiles)
    base_path = _resolve_base_profile_path()
    if args.json:
        items: list[dict[str, str]] = [
            {"name": "base", "path": str(base_path), "layer": "base"}
        ]
        items.extend(
            {
                "name": name,
                "path": str((profile_dir / f"{name}.toml").resolve(strict=False)),
                "layer": "profile",
            }
            for name in names
        )
        _emit_json(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "profile_dir": str(profile_dir),
                "items": items,
            }
        )
        return SUCCESS

    print(f"profile_dir: {profile_dir}")
    print("base")
    if not names:
        print("(no user profiles found)")
        return SUCCESS

    for name in names:
        print(name)
    return SUCCESS


def handle_slurm_validate(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm validate`."""

    profile_name, profile_dir = _resolve_profile_selection(
        profile_name_arg=args.profile,
        profile_dir_arg=args.profile_dir,
    )
    overrides = _collect_override_flags(args)

    try:
        resolved = resolve_slurm_settings(
            profile_name=profile_name,
            profile_dir=profile_dir,
            cli_overrides=overrides,
        )
    except SlurmResolutionError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "profile_name": resolved.profile_name,
        "profile_dir": str(profile_dir),
        "settings": resolved.settings.to_dict(),
        "origins": dict(resolved.origins),
    }
    if args.json:
        _emit_json(payload)
        return SUCCESS

    print(f"Profile {resolved.profile_name!r} resolved successfully.")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return SUCCESS


def handle_slurm_render(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm render`."""

    payload_command = _normalize_payload_command(args.command)
    profile_name, profile_dir = _resolve_profile_selection(
        profile_name_arg=args.profile,
        profile_dir_arg=args.profile_dir,
    )
    overrides = _collect_override_flags(args)

    try:
        resolved = resolve_slurm_settings(
            profile_name=profile_name,
            profile_dir=profile_dir,
            cli_overrides=overrides,
        )
        rendered_settings = _settings_with_expanded_stream_templates(
            settings=resolved.settings,
            run_id=_RENDER_RUN_ID_PREVIEW,
        )
        sbatch_tokens = build_sbatch_command(
            rendered_settings,
            payload_command,
            job_name=None,
        )
    except SlurmResolutionError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc
    except SbatchRuntimeError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    print(json.dumps({"sbatch_tokens": sbatch_tokens}, sort_keys=True))
    return SUCCESS


def handle_slurm_submit(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm submit`."""

    payload_command = _normalize_payload_command(args.command)
    supplied_run_id = _normalize_run_id(args.run_id)
    selected_run_id = supplied_run_id or _default_run_id()
    run_dir = _create_run_dir_with_validation(selected_run_id)
    _append_event_required(
        run_dir,
        {
            "event_type": "submit_requested",
            "run_id": selected_run_id,
            "payload_command": payload_command,
        },
        context="submit_requested",
    )

    try:
        overrides = _collect_override_flags(args)
        prepared = _prepare_submit(
            profile_name_arg=args.profile,
            profile_dir_arg=args.profile_dir,
            cli_overrides=overrides,
            payload_command=payload_command,
            selected_run_id=selected_run_id,
        )
        result = _execute_submit(
            prepared=prepared,
            payload_command=payload_command,
        )
        write_submission_manifest(run_dir, result.manifest_payload)
        _append_event_required(
            run_dir,
            {
                "event_type": "submit_succeeded",
                "run_id": selected_run_id,
                "job_id": result.job_id,
            },
            context="submit_succeeded",
        )
    except (ConfigValidationError, SlurmResolutionError, SlurmProfileStoreError) as exc:
        _append_event_or_raise_combined(
            run_dir,
            {
                "event_type": "submit_failed",
                "run_id": selected_run_id,
                "error": str(exc),
            },
            context="submit_failed",
            primary_error=str(exc),
        )
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc
    except (CondaPreflightError, SbatchRuntimeError, OSError, RuntimeError) as exc:
        _append_event_or_raise_combined(
            run_dir,
            {
                "event_type": "submit_failed",
                "run_id": selected_run_id,
                "error": str(exc),
            },
            context="submit_failed",
            primary_error=f"SLURM submit failed: {exc}",
        )
        raise CLIError(f"SLURM submit failed: {exc}", exit_code=RUNTIME_ERROR) from exc

    _emit_json(
        {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "run_id": selected_run_id,
            "run_dir": str(run_dir),
            "job_id": result.job_id,
        }
    )
    return SUCCESS


def handle_slurm_status(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm status`."""

    run_dir = _run_dir_or_none(args.run_id)
    interval_s = int(args.interval_s) if args.interval_s is not None else 10

    try:
        if args.watch:
            iterator = watch_job_status(args.job_id, interval_s)
            for snapshot in iterator:
                if run_dir is not None:
                    _append_event_required(
                        run_dir,
                        {
                            "event_type": "status_snapshot",
                            "job_id": args.job_id,
                            "snapshot": snapshot,
                        },
                        context="status_snapshot",
                    )
                _emit_status_snapshot(snapshot=snapshot, as_json=bool(args.json))
            return SUCCESS

        snapshot = get_job_status(args.job_id)
        if run_dir is not None:
            _append_event_required(
                run_dir,
                {
                    "event_type": "status_snapshot",
                    "job_id": args.job_id,
                    "snapshot": snapshot,
                },
                context="status_snapshot",
            )
        _emit_status_snapshot(snapshot=snapshot, as_json=bool(args.json))
        return SUCCESS
    except (SchedulerRuntimeError, RuntimeError) as exc:
        if run_dir is not None:
            _append_event_or_raise_combined(
                run_dir,
                {
                    "event_type": "status_failed",
                    "job_id": args.job_id,
                    "error": str(exc),
                },
                context="status_failed",
                primary_error=f"SLURM status failed: {exc}",
            )
        raise CLIError(f"SLURM status failed: {exc}", exit_code=RUNTIME_ERROR) from exc


def handle_slurm_cancel(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm cancel`."""

    run_dir = _run_dir_or_none(args.run_id)
    if run_dir is not None:
        _append_event_required(
            run_dir,
            {
                "event_type": "cancel_requested",
                "job_id": args.job_id,
                "signal": args.signal,
            },
            context="cancel_requested",
        )

    try:
        cancel_job(args.job_id, signal=args.signal)
    except (SchedulerRuntimeError, RuntimeError) as exc:
        if run_dir is not None:
            _append_event_or_raise_combined(
                run_dir,
                {
                    "event_type": "cancel_failed",
                    "job_id": args.job_id,
                    "error": str(exc),
                },
                context="cancel_failed",
                primary_error=f"SLURM cancel failed: {exc}",
            )
        raise CLIError(f"SLURM cancel failed: {exc}", exit_code=RUNTIME_ERROR) from exc

    if run_dir is not None:
        _append_event_required(
            run_dir,
            {
                "event_type": "cancel_succeeded",
                "job_id": args.job_id,
                "signal": args.signal,
            },
            context="cancel_succeeded",
        )

    if args.json:
        _emit_json({"job_id": args.job_id, "cancelled": True})
    else:
        print(f"Cancelled job {args.job_id}.")
    return SUCCESS


def handle_slurm_logs(args: argparse.Namespace) -> int:
    """Handle `hypergoal slurm logs`."""

    run_id = _normalize_run_id(args.run_id, required=True)
    run_dir = _create_run_dir_with_validation(run_id)
    _append_event_required(
        run_dir,
        {
            "event_type": "logs_requested",
            "run_id": run_id,
            "stream": args.stream,
            "follow": bool(args.follow),
        },
        context="logs_requested",
    )

    manifest_path = run_dir / "submission.json"
    if not manifest_path.exists():
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message="Missing submission manifest. Run `hypergoal slurm submit --run-id <id> ...` first.",
            detail="missing submission manifest",
            exit_code=VALIDATION_ERROR,
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message=f"Unable to read submission manifest at {manifest_path}: {exc}",
            detail=f"unable to read submission manifest: {exc}",
            exit_code=RUNTIME_ERROR,
        )
    except json.JSONDecodeError as exc:
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message=(
                f"Submission manifest is malformed JSON at {manifest_path}: {exc}. "
                "Re-submit to regenerate artifacts."
            ),
            detail=f"malformed submission manifest JSON: {exc}",
            exit_code=VALIDATION_ERROR,
        )

    if not isinstance(manifest, Mapping):
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message="Submission manifest payload must be a JSON object.",
            detail="submission manifest payload is not a JSON object",
            exit_code=VALIDATION_ERROR,
        )

    stream_paths_raw = manifest.get("stream_paths")
    if not isinstance(stream_paths_raw, dict):
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message="Submission manifest does not contain stream paths for logs.",
            detail="missing stream_paths in submission manifest",
            exit_code=VALIDATION_ERROR,
        )

    try:
        streams = _select_stream_paths(
            stream_paths_raw=stream_paths_raw, stream=args.stream
        )
    except CLIError as exc:
        _raise_logs_error(
            run_dir=run_dir,
            run_id=run_id,
            message=exc.message,
            detail=exc.message,
            exit_code=exc.exit_code,
        )

    if args.follow:
        missing = [(label, path) for label, path in streams if not path.exists()]
        if missing:
            missing_summary = ", ".join(f"{label}: {path}" for label, path in missing)
            _raise_logs_error(
                run_dir=run_dir,
                run_id=run_id,
                message=f"Log stream path does not exist for follow mode: {missing_summary}",
                detail=f"missing stream path(s) for follow: {missing_summary}",
                exit_code=VALIDATION_ERROR,
            )
        try:
            _follow_log_streams(streams)
        except OSError as exc:
            _raise_logs_error(
                run_dir=run_dir,
                run_id=run_id,
                message=f"Failed to follow log streams: {exc}",
                detail=f"follow operation failed: {exc}",
                exit_code=RUNTIME_ERROR,
            )
        return SUCCESS

    for label, path in streams:
        if not path.exists():
            _raise_logs_error(
                run_dir=run_dir,
                run_id=run_id,
                message=f"Log stream path does not exist for {label}: {path}",
                detail=f"missing {label} stream path {path}",
                exit_code=VALIDATION_ERROR,
            )
        print(f"== {label}: {path} ==")
        try:
            print(path.read_text(encoding="utf-8"), end="")
        except OSError as exc:
            _raise_logs_error(
                run_dir=run_dir,
                run_id=run_id,
                message=f"Failed to read {label} log stream at {path}: {exc}",
                detail=f"failed to read {label} stream {path}: {exc}",
                exit_code=RUNTIME_ERROR,
            )

    return SUCCESS


def _resolve_profile_selection(
    *,
    profile_name_arg: str | None,
    profile_dir_arg: str | None,
) -> tuple[str, Path]:
    resolved_config = resolve_config(scope="all")

    if profile_name_arg is not None and profile_name_arg.strip():
        profile_name = profile_name_arg.strip()
    else:
        entry = resolved_config.entries["slurm.default_profile"].value
        if not isinstance(entry, str):
            raise CLIError(
                "Resolved `slurm.default_profile` is invalid; expected a string.",
                exit_code=VALIDATION_ERROR,
            )
        profile_name = entry

    if profile_dir_arg is not None and profile_dir_arg.strip():
        path = Path(profile_dir_arg).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve(strict=False)
        return profile_name, path

    entry = resolved_config.entries["slurm.profile_dir"].value
    if not isinstance(entry, str):
        raise CLIError(
            "Resolved `slurm.profile_dir` is invalid; expected a string.",
            exit_code=VALIDATION_ERROR,
        )

    path = Path(entry).expanduser()
    if not path.is_absolute():
        base = resolved_config.paths.project_root or Path.cwd()
        path = (base / path).resolve(strict=False)

    return profile_name, path


def _collect_override_flags(args: argparse.Namespace) -> dict[str, object]:
    mapping = {
        "partition": "partition",
        "time": "time",
        "memory": "memory",
        "gpus": "gpus",
        "cpus_per_task": "cpus_per_task",
        "nodes": "nodes",
        "ntasks_per_node": "ntasks_per_node",
        "conda_executable": "conda_executable",
        "conda_env": "conda_env",
        "conda_prefix": "conda_prefix",
        "qos": "qos",
        "account": "account",
        "constraint": "constraint",
        "nodelist": "nodelist",
        "output": "output",
        "error": "error",
        "status_interval_s": "status_interval_s",
    }

    overrides: dict[str, object] = {}
    for arg_key, profile_key in mapping.items():
        value = getattr(args, arg_key, None)
        if value is not None:
            overrides[profile_key] = value

    required_env_values = getattr(args, "required_env", None)
    if isinstance(required_env_values, list) and required_env_values:
        overrides["required_env"] = required_env_values

    return overrides


def _prepare_submit(
    *,
    profile_name_arg: str | None,
    profile_dir_arg: str | None,
    cli_overrides: Mapping[str, object],
    payload_command: Sequence[str],
    selected_run_id: str,
) -> PreparedSlurmSubmit:
    profile_name, profile_dir = _resolve_profile_selection(
        profile_name_arg=profile_name_arg,
        profile_dir_arg=profile_dir_arg,
    )
    return prepare_slurm_submit(
        SlurmSubmitRequest(
            profile_name=profile_name,
            profile_dir=profile_dir,
            cli_overrides=dict(cli_overrides),
            payload_command=tuple(payload_command),
            run_id=selected_run_id,
            job_name=selected_run_id,
            working_dir=_resolve_slurm_base_dir(),
            manifest_cwd=Path.cwd().resolve(strict=False),
        ),
        validate_conda_execution_fn=validate_conda_execution,
    )


def _execute_submit(
    *,
    prepared: PreparedSlurmSubmit,
    payload_command: Sequence[str],
) -> _ExecutedSubmit:
    result = execute_slurm_submit(
        prepared,
        submit_sbatch_fn=submit_sbatch,
    )
    manifest_payload = dict(result.manifest_payload)
    manifest_payload["payload_command"] = list(payload_command)
    return _ExecutedSubmit(job_id=result.job_id, manifest_payload=manifest_payload)


def _settings_with_expanded_stream_templates(
    *,
    settings: SlurmSettings,
    run_id: str,
) -> SlurmSettings:
    return expand_stream_templates(settings=settings, run_id=run_id)


def _normalize_payload_command(tokens: Sequence[str]) -> list[str]:
    normalized = list(tokens)
    if normalized and normalized[0] == "--":
        normalized = normalized[1:]
    if not normalized:
        raise CLIError(
            "Missing payload command after `--`. "
            "Fix: `hypergoal slurm <submit|render> ... -- <command ...>`.",
            exit_code=VALIDATION_ERROR,
        )
    return normalized


def _add_override_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--partition", type=str, default=None)
    parser.add_argument("--time", type=str, default=None)
    parser.add_argument("--memory", type=str, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument("--nodes", type=int, default=None)
    parser.add_argument("--ntasks-per-node", type=int, default=None)
    parser.add_argument("--conda-executable", type=str, default=None)
    parser.add_argument("--conda-env", type=str, default=None)
    parser.add_argument("--conda-prefix", type=str, default=None)
    parser.add_argument("--qos", type=str, default=None)
    parser.add_argument("--account", type=str, default=None)
    parser.add_argument("--constraint", type=str, default=None)
    parser.add_argument("--nodelist", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--error", type=str, default=None)
    parser.add_argument("--required-env", action="append", default=None)
    parser.add_argument("--status-interval-s", type=int, default=None)


def _default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"slurm-{stamp}-{uuid.uuid4().hex[:8]}"


def _resolve_stream_paths(
    *,
    settings: SlurmSettings,
    cwd: Path,
    run_id: str,
    job_id: str,
) -> dict[str, str | None]:
    return resolve_stream_paths(
        settings=settings,
        cwd=cwd,
        run_id=run_id,
        job_id=job_id,
    )


def _resolve_stream_path(
    raw: object,
    *,
    cwd: Path,
    run_id: str,
    job_id: str,
) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None

    expanded = raw.replace("%r", run_id).replace("%j", job_id).strip()
    if not expanded:
        return None

    path = Path(expanded).expanduser()
    if not path.is_absolute():
        path = (cwd / path).resolve(strict=False)
    return path


def _run_dir_or_none(run_id: str | None) -> Path | None:
    token = _normalize_run_id(run_id)
    if token is None:
        return None
    return _create_run_dir_with_validation(token)


def _normalize_run_id(run_id: str | None, *, required: bool = False) -> str | None:
    if run_id is None:
        if required:
            raise CLIError(
                "Missing required --run-id value.",
                exit_code=VALIDATION_ERROR,
            )
        return None

    token = run_id.strip()
    if not token:
        raise CLIError(
            "Invalid --run-id: must be a non-empty string.",
            exit_code=VALIDATION_ERROR,
        )
    try:
        return validate_run_id(token)
    except ValueError as exc:
        raise CLIError(
            f"Invalid --run-id {token!r}: {exc}",
            exit_code=VALIDATION_ERROR,
        ) from exc


def _create_run_dir_with_validation(run_id: str) -> Path:
    try:
        return create_run_dir(run_id, root=_resolve_slurm_runs_root())
    except ValueError as exc:
        raise CLIError(
            f"Invalid --run-id {run_id!r}: {exc}",
            exit_code=VALIDATION_ERROR,
        ) from exc
    except OSError as exc:
        raise CLIError(
            f"Unable to create SLURM run directory for --run-id {run_id!r}: {exc}",
            exit_code=RUNTIME_ERROR,
        ) from exc


def _resolve_base_profile_path() -> Path:
    return (
        Path(__file__).resolve().parent.parent / "slurm" / "profiles" / "base.toml"
    ).resolve(strict=False)


def _resolve_slurm_runs_root() -> Path:
    return (_resolve_slurm_base_dir() / ".hypergoal" / "runs" / "slurm").resolve(
        strict=False
    )


def _resolve_slurm_base_dir() -> Path:
    resolved = resolve_config(scope="all")
    return resolved.paths.project_root or Path.cwd()


def _emit_status_snapshot(*, snapshot: Mapping[str, object], as_json: bool) -> None:
    if as_json:
        _emit_json(dict(snapshot))
        return

    state = snapshot.get("state", "unknown")
    source = snapshot.get("source", "unknown")
    print(f"job {snapshot.get('job_id', '?')}: state={state} source={source}")


def _select_stream_paths(
    *,
    stream_paths_raw: Mapping[str, object],
    stream: str,
) -> list[tuple[str, Path]]:
    out_raw = stream_paths_raw.get("out")
    err_raw = stream_paths_raw.get("err")

    out_path = Path(out_raw).expanduser() if isinstance(out_raw, str) else None
    err_path = Path(err_raw).expanduser() if isinstance(err_raw, str) else None

    selected: list[tuple[str, Path]] = []
    if stream in {"out", "both"}:
        if out_path is None:
            raise CLIError(
                "Output stream path is unavailable in submission manifest.",
                exit_code=VALIDATION_ERROR,
            )
        selected.append(("out", out_path))
    if stream in {"err", "both"}:
        if err_path is None:
            raise CLIError(
                "Error stream path is unavailable in submission manifest.",
                exit_code=VALIDATION_ERROR,
            )
        selected.append(("err", err_path))

    return selected


def _follow_log_streams(streams: Sequence[tuple[str, Path]]) -> None:
    offsets: dict[str, int] = {}
    for label, path in streams:
        offsets[label] = 0
        print(f"== following {label}: {path} ==")

    try:
        while True:
            for label, path in streams:
                if not path.exists():
                    continue
                with path.open("r", encoding="utf-8") as fp:
                    fp.seek(offsets[label])
                    chunk = fp.read()
                    offsets[label] = fp.tell()
                if chunk:
                    print(chunk, end="")
            time.sleep(0.5)
    except KeyboardInterrupt:
        return


def _raise_logs_error(
    *,
    run_dir: Path,
    run_id: str,
    message: str,
    detail: str,
    exit_code: int,
) -> None:
    try:
        append_event(
            run_dir,
            {
                "event_type": "logs_failed",
                "run_id": run_id,
                "error": detail,
            },
        )
    except OSError as exc:
        raise CLIError(
            f"{message} (also failed to write logs_failed event: {exc})",
            exit_code=RUNTIME_ERROR,
        ) from exc
    raise CLIError(message, exit_code=exit_code)


def _emit_json(payload: Mapping[str, object]) -> None:
    print(json.dumps(dict(payload), sort_keys=True))


def _append_event_required(
    run_dir: Path, event: Mapping[str, object], *, context: str
) -> None:
    try:
        append_event(run_dir, event)
    except OSError as exc:
        raise CLIError(
            f"Failed to write SLURM run event {context!r} under {run_dir}: {exc}",
            exit_code=RUNTIME_ERROR,
        ) from exc


def _append_event_or_raise_combined(
    run_dir: Path,
    event: Mapping[str, object],
    *,
    context: str,
    primary_error: str,
) -> None:
    try:
        append_event(run_dir, event)
    except OSError as exc:
        raise CLIError(
            f"{primary_error} (also failed to write SLURM run event {context!r}: {exc})",
            exit_code=RUNTIME_ERROR,
        ) from exc
