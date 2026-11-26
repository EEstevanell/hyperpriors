"""`hypergoal experiments ...` command handlers."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path

from hypergoal.cli.common import RUNTIME_ERROR, SUCCESS, VALIDATION_ERROR, CLIError
from hypergoal.config.resolver import resolve_config
from hypergoal.config.schema import CONFIG_SCHEMA_VERSION, ConfigValidationError
from hypergoal.experiments.catalog import (
    ExperimentSuiteTask,
    ExperimentSuiteValidationError,
    plan_experiment_suite,
)
from hypergoal.examples.official_test_recovery import (
    OfficialTestRecoveryValidationError,
    RecoveryTask,
    plan_official_test_recovery,
)
from hypergoal.slurm.conda import CondaPreflightError
from hypergoal.slurm.profile_store import SlurmProfileStoreError
from hypergoal.slurm.run_artifacts import append_event, write_submission_manifest
from hypergoal.slurm.resolver import SlurmResolutionError
from hypergoal.slurm.sbatch import SbatchRuntimeError
from hypergoal.slurm.submit_ops import (
    PreparedSlurmSubmit,
    SlurmSubmitRequest,
    execute_slurm_submit,
    prepare_slurm_submit,
)


@dataclass(frozen=True, slots=True)
class _PreparedSuiteTask:
    """One suite task paired with its prepared SLURM submission."""

    task: ExperimentSuiteTask
    prepared: PreparedSlurmSubmit


@dataclass(frozen=True, slots=True)
class _PreparedRecoveryTask:
    """One recovery task paired with its prepared SLURM submission."""

    task: RecoveryTask
    prepared: PreparedSlurmSubmit


def register_experiments_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register `experiments` command tree under top-level subparsers."""

    experiments_parser = subparsers.add_parser(
        "experiments",
        help="Plan and submit research experiment suites.",
    )
    experiments_subparsers = experiments_parser.add_subparsers(
        dest="experiments_command"
    )
    experiments_subparsers.required = True

    run_slurm_parser = experiments_subparsers.add_parser(
        "run-slurm",
        help="Expand a suite selector and submit one SLURM job per task.",
    )
    run_slurm_parser.add_argument("selector", type=str)
    run_slurm_parser.add_argument("--ignore-seeds", type=str, default=None)
    run_slurm_parser.add_argument("--profile-dir", type=str, default=None)
    run_slurm_parser.add_argument("--dry-run", action="store_true")
    run_slurm_parser.add_argument("--json", action="store_true")
    run_slurm_parser.add_argument("--replace-existing", action="store_true")
    run_slurm_parser.set_defaults(handler=handle_experiments_run_slurm)

    recover_parser = experiments_subparsers.add_parser(
        "recover-official-test",
        help="Plan and submit manifest-driven official-test recovery jobs.",
    )
    recover_parser.add_argument("selector", type=str, nargs="?")
    recover_parser.add_argument(
        "--run-id",
        action="append",
        default=None,
        dest="run_ids",
        help="Recover one exact logical run id. Repeat for multiple runs.",
    )
    recover_parser.add_argument("--profile-dir", type=str, default=None)
    recover_parser.add_argument("--dry-run", action="store_true")
    recover_parser.add_argument("--json", action="store_true")
    recover_parser.set_defaults(handler=handle_experiments_recover_official_test)


def handle_experiments_run_slurm(args: argparse.Namespace) -> int:
    """Handle `hypergoal experiments run-slurm <selector>`."""

    ignore_seeds = _parse_ignore_seeds(args.ignore_seeds)
    try:
        project_root = _resolve_project_root()
        profile_dir = _resolve_profile_dir(profile_dir_arg=args.profile_dir)
        tasks = plan_experiment_suite(
            args.selector,
            ignore_seeds=ignore_seeds,
            project_root=project_root,
            replace_existing=bool(args.replace_existing),
        )
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc
    except ExperimentSuiteValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    if args.dry_run:
        _emit_dry_run(selector=args.selector, tasks=tasks, as_json=bool(args.json))
        return SUCCESS

    prepared_tasks = _prepare_suite_tasks(
        tasks=tasks,
        profile_dir=profile_dir,
        project_root=project_root,
    )

    results: list[dict[str, object]] = []
    for item in prepared_tasks:
        task = item.task
        _append_required_event(
            task.slurm_run_dir,
            {
                "event_type": "submit_requested",
                "selector_leaf": task.selector_leaf,
                "run_id": task.logical_run_id,
                "seed": task.seed,
                "payload_command": list(task.payload_command),
            },
            context="submit_requested",
        )
        try:
            result = execute_slurm_submit(item.prepared)
            manifest_payload = dict(result.manifest_payload)
            manifest_payload.update(
                {
                    "selector_leaf": task.selector_leaf,
                    "suite": task.suite,
                    "approach": task.approach,
                    "seed": task.seed,
                    "example_name": task.example_name,
                    "example_run_root": str(task.example_run_root),
                    "slurm_run_dir": str(task.slurm_run_dir),
                }
            )
            _write_submission_manifest_required(
                run_dir=task.slurm_run_dir,
                payload=manifest_payload,
            )
        except (SbatchRuntimeError, OSError, RuntimeError) as exc:
            _append_required_event(
                task.slurm_run_dir,
                {
                    "event_type": "submit_failed",
                    "selector_leaf": task.selector_leaf,
                    "run_id": task.logical_run_id,
                    "seed": task.seed,
                    "error": str(exc),
                },
                context="submit_failed",
            )
            raise CLIError(
                f"Experiment suite submission failed for {task.logical_run_id}: {exc}",
                exit_code=RUNTIME_ERROR,
            ) from exc
        _append_required_event(
            task.slurm_run_dir,
            {
                "event_type": "submit_succeeded",
                "selector_leaf": task.selector_leaf,
                "run_id": task.logical_run_id,
                "seed": task.seed,
                "job_id": result.job_id,
            },
            context="submit_succeeded",
        )

        results.append(
            {
                **task.to_dict(),
                "job_id": result.job_id,
                "stream_paths": manifest_payload.get("stream_paths", {}),
            }
        )

    _emit_submit_results(
        selector=args.selector, results=results, as_json=bool(args.json)
    )
    return SUCCESS


def handle_experiments_recover_official_test(args: argparse.Namespace) -> int:
    """Handle `hypergoal experiments recover-official-test`."""

    try:
        project_root = _resolve_project_root()
        profile_dir = _resolve_profile_dir(profile_dir_arg=args.profile_dir)
        plan = plan_official_test_recovery(
            selector=args.selector,
            run_ids=tuple(args.run_ids or ()),
            project_root=project_root,
            write_manifests=not bool(args.dry_run),
        )
    except ConfigValidationError as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc
    except (OfficialTestRecoveryValidationError, ExperimentSuiteValidationError) as exc:
        raise CLIError(str(exc), exit_code=VALIDATION_ERROR) from exc

    if args.dry_run:
        _emit_recovery_dry_run(
            targeting_mode="run_ids" if args.run_ids else "selector",
            selector=args.selector,
            run_ids=tuple(args.run_ids or ()),
            tasks=plan.tasks,
            excluded=plan.excluded,
            as_json=bool(args.json),
        )
        return SUCCESS

    if not plan.tasks:
        target_label = ", ".join(args.run_ids) if args.run_ids else repr(args.selector)
        raise CLIError(
            f"No recoverable runs remain for {target_label}.",
            exit_code=VALIDATION_ERROR,
        )

    prepared_tasks = _prepare_recovery_tasks(
        tasks=plan.tasks,
        profile_dir=profile_dir,
        project_root=project_root,
    )

    results: list[dict[str, object]] = []
    for item in prepared_tasks:
        task = item.task
        _append_required_event(
            task.slurm_run_dir,
            {
                "event_type": "submit_requested",
                "workflow": "recover-official-test",
                "selector_leaf": task.selector_leaf,
                "run_id": task.logical_run_id,
                "seed": task.seed,
                "payload_command": list(task.payload_command),
                "manifest_path": str(task.manifest_path),
            },
            context="recovery submit_requested",
        )
        try:
            result = execute_slurm_submit(item.prepared)
            manifest_payload = dict(result.manifest_payload)
            manifest_payload.update(
                {
                    "workflow": "recover-official-test",
                    "selector_leaf": task.selector_leaf,
                    "suite": task.suite,
                    "approach": task.approach,
                    "seed": task.seed,
                    "logical_run_id": task.logical_run_id,
                    "run_root": str(task.run_root),
                    "manifest_path": str(task.manifest_path),
                    "slurm_run_dir": str(task.slurm_run_dir),
                }
            )
            _write_submission_manifest_required(
                run_dir=task.slurm_run_dir,
                payload=manifest_payload,
            )
        except (SbatchRuntimeError, OSError, RuntimeError) as exc:
            _append_required_event(
                task.slurm_run_dir,
                {
                    "event_type": "submit_failed",
                    "workflow": "recover-official-test",
                    "selector_leaf": task.selector_leaf,
                    "run_id": task.logical_run_id,
                    "seed": task.seed,
                    "error": str(exc),
                },
                context="recovery submit_failed",
            )
            raise CLIError(
                "Official-test recovery submission failed for "
                f"{task.logical_run_id}: {exc}",
                exit_code=RUNTIME_ERROR,
            ) from exc
        _append_required_event(
            task.slurm_run_dir,
            {
                "event_type": "submit_succeeded",
                "workflow": "recover-official-test",
                "selector_leaf": task.selector_leaf,
                "run_id": task.logical_run_id,
                "seed": task.seed,
                "job_id": result.job_id,
            },
            context="recovery submit_succeeded",
        )
        results.append(
            {
                **task.to_dict(),
                "job_id": result.job_id,
                "stream_paths": manifest_payload.get("stream_paths", {}),
            }
        )

    _emit_recovery_submit_results(
        targeting_mode="run_ids" if args.run_ids else "selector",
        selector=args.selector,
        run_ids=tuple(args.run_ids or ()),
        results=results,
        excluded=plan.excluded,
        as_json=bool(args.json),
    )
    return SUCCESS


def _prepare_suite_tasks(
    *,
    tasks: Iterable[ExperimentSuiteTask],
    profile_dir: Path,
    project_root: Path,
) -> list[_PreparedSuiteTask]:
    prepared_tasks: list[_PreparedSuiteTask] = []
    for task in tasks:
        request = _build_submit_request(
            task=task,
            profile_dir=profile_dir,
            project_root=project_root,
        )
        try:
            prepared = prepare_slurm_submit(request)
        except (
            ConfigValidationError,
            SlurmResolutionError,
            SlurmProfileStoreError,
        ) as exc:
            raise CLIError(
                f"Experiment suite preflight failed for {task.logical_run_id}: {exc}",
                exit_code=VALIDATION_ERROR,
            ) from exc
        except (CondaPreflightError, SbatchRuntimeError, OSError, RuntimeError) as exc:
            raise CLIError(
                f"Experiment suite preflight failed for {task.logical_run_id}: {exc}",
                exit_code=RUNTIME_ERROR,
            ) from exc
        prepared_tasks.append(_PreparedSuiteTask(task=task, prepared=prepared))
    return prepared_tasks


def _prepare_recovery_tasks(
    *,
    tasks: Iterable[RecoveryTask],
    profile_dir: Path,
    project_root: Path,
) -> list[_PreparedRecoveryTask]:
    prepared_tasks: list[_PreparedRecoveryTask] = []
    for task in tasks:
        request = _build_recovery_submit_request(
            task=task,
            profile_dir=profile_dir,
            project_root=project_root,
        )
        try:
            prepared = prepare_slurm_submit(request)
        except (
            ConfigValidationError,
            SlurmResolutionError,
            SlurmProfileStoreError,
        ) as exc:
            raise CLIError(
                f"Official-test recovery preflight failed for {task.logical_run_id}: {exc}",
                exit_code=VALIDATION_ERROR,
            ) from exc
        except (CondaPreflightError, SbatchRuntimeError, OSError, RuntimeError) as exc:
            raise CLIError(
                f"Official-test recovery preflight failed for {task.logical_run_id}: {exc}",
                exit_code=RUNTIME_ERROR,
            ) from exc
        prepared_tasks.append(_PreparedRecoveryTask(task=task, prepared=prepared))
    return prepared_tasks


def _build_submit_request(
    *,
    task: ExperimentSuiteTask,
    profile_dir: Path,
    project_root: Path,
) -> SlurmSubmitRequest:
    return SlurmSubmitRequest(
        profile_name=task.profile_name,
        profile_dir=profile_dir,
        cli_overrides=(
            {"required_env": list(task.required_env)} if task.required_env else {}
        ),
        payload_command=task.payload_command,
        run_id=task.logical_run_id,
        job_name=task.logical_run_id,
        working_dir=project_root,
        manifest_cwd=Path.cwd().resolve(strict=False),
        explicit_output_path=task.slurm_stdout_path,
        explicit_error_path=task.slurm_stderr_path,
    )


def _build_recovery_submit_request(
    *,
    task: RecoveryTask,
    profile_dir: Path,
    project_root: Path,
) -> SlurmSubmitRequest:
    return SlurmSubmitRequest(
        profile_name=task.profile_name,
        profile_dir=profile_dir,
        cli_overrides={},
        payload_command=task.payload_command,
        run_id=f"recover-{task.logical_run_id}",
        job_name=f"recover-{task.logical_run_id}",
        working_dir=project_root,
        manifest_cwd=Path.cwd().resolve(strict=False),
        explicit_output_path=task.slurm_stdout_path,
        explicit_error_path=task.slurm_stderr_path,
    )


def _parse_ignore_seeds(raw_value: str | None) -> frozenset[int]:
    if raw_value is None:
        return frozenset()

    stripped = raw_value.strip()
    if not stripped:
        raise CLIError(
            "Malformed --ignore-seeds: expected a comma-separated list of integers.",
            exit_code=VALIDATION_ERROR,
        )

    values: list[int] = []
    seen: set[int] = set()
    for token in stripped.split(","):
        candidate = token.strip()
        if not candidate:
            raise CLIError(
                "Malformed --ignore-seeds: empty seed value detected.",
                exit_code=VALIDATION_ERROR,
            )
        try:
            seed = int(candidate)
        except ValueError as exc:
            raise CLIError(
                "Malformed --ignore-seeds: expected integers such as `43,44`.",
                exit_code=VALIDATION_ERROR,
            ) from exc
        if seed in seen:
            raise CLIError(
                f"Malformed --ignore-seeds: duplicate seed value {seed}.",
                exit_code=VALIDATION_ERROR,
            )
        seen.add(seed)
        values.append(seed)
    return frozenset(values)


def _resolve_project_root() -> Path:
    resolved = resolve_config(scope="all")
    project_root = resolved.paths.project_root or Path.cwd()
    return project_root.resolve(strict=False)


def _resolve_profile_dir(*, profile_dir_arg: str | None) -> Path:
    if profile_dir_arg is not None and profile_dir_arg.strip():
        candidate = Path(profile_dir_arg).expanduser()
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve(strict=False)
        return candidate

    resolved = resolve_config(scope="all")
    entry = resolved.entries["slurm.profile_dir"].value
    if not isinstance(entry, str):
        raise CLIError(
            "Resolved `slurm.profile_dir` is invalid; expected a string.",
            exit_code=VALIDATION_ERROR,
        )

    path = Path(entry).expanduser()
    if not path.is_absolute():
        base = resolved.paths.project_root or Path.cwd()
        path = (base / path).resolve(strict=False)
    return path


def _emit_dry_run(
    *,
    selector: str,
    tasks: Iterable[ExperimentSuiteTask],
    as_json: bool,
) -> None:
    task_payloads = [task.to_dict() for task in tasks]
    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "selector": selector,
        "dry_run": True,
        "task_count": len(task_payloads),
        "tasks": task_payloads,
    }
    if as_json:
        _emit_json(payload)
        return

    print(f"selector: {selector}")
    print(f"tasks: {len(task_payloads)}")
    for item in task_payloads:
        print(
            f"- {item['selector_leaf']} seed={item['seed']} "
            f"profile={item['profile_name']} example={item['example_name']}"
        )
        print(f"  run_root={item['example_run_root']}")
        print(f"  slurm_run_dir={item['slurm_run_dir']}")
        print(f"  stdout={item['slurm_stdout_path']}")
        print(f"  stderr={item['slurm_stderr_path']}")


def _emit_submit_results(
    *,
    selector: str,
    results: list[dict[str, object]],
    as_json: bool,
) -> None:
    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "selector": selector,
        "submitted_count": len(results),
        "tasks": results,
    }
    if as_json:
        _emit_json(payload)
        return

    print(f"selector: {selector}")
    print(f"submitted: {len(results)}")
    for item in results:
        print(
            f"- {item['selector_leaf']} seed={item['seed']} job_id={item['job_id']} "
            f"profile={item['profile_name']}"
        )


def _emit_recovery_dry_run(
    *,
    targeting_mode: str,
    selector: str | None,
    run_ids: tuple[str, ...],
    tasks: Iterable[RecoveryTask],
    excluded: Iterable[dict[str, object]],
    as_json: bool,
) -> None:
    task_payloads = [task.to_dict() for task in tasks]
    excluded_payloads = list(excluded)
    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "targeting_mode": targeting_mode,
        "selector": selector,
        "run_ids": list(run_ids),
        "dry_run": True,
        "task_count": len(task_payloads),
        "excluded_count": len(excluded_payloads),
        "tasks": task_payloads,
        "excluded": excluded_payloads,
    }
    if as_json:
        _emit_json(payload)
        return

    if targeting_mode == "selector":
        print(f"selector: {selector}")
    else:
        print(f"run_ids: {', '.join(run_ids)}")
    print(f"recoverable_runs: {len(task_payloads)}")
    print(f"excluded_runs: {len(excluded_payloads)}")
    for item in task_payloads:
        print(
            f"- {item['selector_leaf']} seed={item['seed']} profile={item['profile_name']} "
            f"manifest={item['manifest_path']}"
        )


def _emit_recovery_submit_results(
    *,
    targeting_mode: str,
    selector: str | None,
    run_ids: tuple[str, ...],
    results: list[dict[str, object]],
    excluded: Iterable[dict[str, object]],
    as_json: bool,
) -> None:
    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "targeting_mode": targeting_mode,
        "selector": selector,
        "run_ids": list(run_ids),
        "submitted_count": len(results),
        "excluded_count": len(list(excluded)),
        "tasks": results,
    }
    if as_json:
        _emit_json(payload)
        return

    if targeting_mode == "selector":
        print(f"selector: {selector}")
    else:
        print(f"run_ids: {', '.join(run_ids)}")
    print(f"submitted: {len(results)}")
    for item in results:
        print(
            f"- {item['selector_leaf']} seed={item['seed']} job_id={item['job_id']} "
            f"profile={item['profile_name']}"
        )


def _append_required_event(
    run_dir: Path,
    payload: dict[str, object],
    *,
    context: str,
) -> None:
    try:
        append_event(run_dir, payload)
    except OSError as exc:
        raise CLIError(
            f"Failed to write SLURM run event during {context}: {exc}",
            exit_code=RUNTIME_ERROR,
        ) from exc


def _write_submission_manifest_required(
    *,
    run_dir: Path,
    payload: dict[str, object],
) -> None:
    try:
        write_submission_manifest(run_dir, payload)
    except OSError as exc:
        raise CLIError(
            f"Failed to write SLURM submission manifest: {exc}",
            exit_code=RUNTIME_ERROR,
        ) from exc


def _emit_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


__all__ = [
    "handle_experiments_recover_official_test",
    "handle_experiments_run_slurm",
    "register_experiments_commands",
]
