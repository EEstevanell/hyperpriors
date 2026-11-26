"""Reusable SLURM submission helpers shared across CLI entrypoints."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import os
from pathlib import Path

from hypergoal.slurm.conda import validate_conda_execution
from hypergoal.slurm.models import ResolvedSlurmSettings, SlurmSettings
from hypergoal.slurm.resolver import resolve_slurm_settings
from hypergoal.slurm.sbatch import build_sbatch_command, submit_sbatch


@dataclass(frozen=True, slots=True)
class SlurmSubmitRequest:
    """Input contract for one submit operation."""

    profile_name: str
    profile_dir: Path
    cli_overrides: Mapping[str, object]
    payload_command: tuple[str, ...]
    run_id: str
    job_name: str | None
    working_dir: Path
    manifest_cwd: Path
    explicit_output_path: Path | None = None
    explicit_error_path: Path | None = None


@dataclass(frozen=True, slots=True)
class PreparedSlurmSubmit:
    """Prepared submit payload ready for sbatch execution."""

    request: SlurmSubmitRequest
    resolved: ResolvedSlurmSettings
    sbatch_tokens: list[str]


@dataclass(frozen=True, slots=True)
class SlurmSubmitResult:
    """Completed submit result plus deterministic manifest payload."""

    job_id: str
    manifest_payload: dict[str, object]


def prepare_slurm_submit(
    request: SlurmSubmitRequest,
    *,
    validate_conda_execution_fn: Callable[
        [SlurmSettings], None
    ] = validate_conda_execution,
) -> PreparedSlurmSubmit:
    """Resolve settings, validate execution environment, and build sbatch tokens."""

    resolved = resolve_slurm_settings(
        profile_name=request.profile_name,
        profile_dir=request.profile_dir,
        cli_overrides=request.cli_overrides,
    )
    effective_settings = _settings_for_request(
        settings=resolved.settings,
        request=request,
    )
    resolved = replace(resolved, settings=effective_settings)
    _validate_required_env(effective_settings)
    validate_conda_execution_fn(effective_settings)
    _prepare_stream_output_dirs(
        settings=effective_settings,
        cwd=request.working_dir,
        run_id=request.run_id,
    )
    sbatch_tokens = build_sbatch_command(
        effective_settings,
        request.payload_command,
        job_name=request.job_name,
    )
    return PreparedSlurmSubmit(
        request=request,
        resolved=resolved,
        sbatch_tokens=sbatch_tokens,
    )


def execute_slurm_submit(
    prepared: PreparedSlurmSubmit,
    *,
    submit_sbatch_fn: Callable[[Sequence[str]], str] = submit_sbatch,
) -> SlurmSubmitResult:
    """Execute `sbatch` and construct manifest payload."""

    job_id = submit_sbatch_fn(prepared.sbatch_tokens)
    stream_paths = resolve_stream_paths(
        settings=prepared.resolved.settings,
        cwd=prepared.request.working_dir,
        run_id=prepared.request.run_id,
        job_id=job_id,
    )
    return SlurmSubmitResult(
        job_id=job_id,
        manifest_payload={
            "profile_name": prepared.resolved.profile_name,
            "settings": prepared.resolved.settings.to_dict(),
            "origins": dict(prepared.resolved.origins),
            "sbatch_tokens": prepared.sbatch_tokens,
            "payload_command": list(prepared.request.payload_command),
            "cwd": str(prepared.request.manifest_cwd),
            "timestamp": _utc_now_iso(),
            "job_id": job_id,
            "stream_paths": stream_paths,
        },
    )


def submit_slurm_job(
    request: SlurmSubmitRequest,
    *,
    validate_conda_execution_fn: Callable[
        [SlurmSettings], None
    ] = validate_conda_execution,
    submit_sbatch_fn: Callable[[Sequence[str]], str] = submit_sbatch,
) -> SlurmSubmitResult:
    """Prepare and submit one SLURM job."""

    prepared = prepare_slurm_submit(
        request,
        validate_conda_execution_fn=validate_conda_execution_fn,
    )
    return execute_slurm_submit(prepared, submit_sbatch_fn=submit_sbatch_fn)


def expand_stream_templates(*, settings: SlurmSettings, run_id: str) -> SlurmSettings:
    """Expand `%r` run-scoped templates inside resolved settings."""

    expanded_output = _expand_stream_template(settings.output, run_id=run_id)
    expanded_error = _expand_stream_template(settings.error, run_id=run_id)
    if expanded_output == settings.output and expanded_error == settings.error:
        return settings
    return replace(settings, output=expanded_output, error=expanded_error)


def resolve_stream_paths(
    *,
    settings: SlurmSettings,
    cwd: Path,
    run_id: str,
    job_id: str,
) -> dict[str, str | None]:
    """Resolve final stdout/stderr paths for manifest storage."""

    resolved_out = _resolve_stream_path(
        settings.output,
        cwd=cwd,
        run_id=run_id,
        job_id=job_id,
    )
    resolved_err = _resolve_stream_path(
        settings.error,
        cwd=cwd,
        run_id=run_id,
        job_id=job_id,
    )
    return {
        "out": str(resolved_out) if resolved_out is not None else None,
        "err": str(resolved_err) if resolved_err is not None else None,
    }


def _settings_for_request(
    *,
    settings: SlurmSettings,
    request: SlurmSubmitRequest,
) -> SlurmSettings:
    expanded_settings = expand_stream_templates(
        settings=settings, run_id=request.run_id
    )
    if request.explicit_output_path is None and request.explicit_error_path is None:
        return expanded_settings
    return replace(
        expanded_settings,
        output=_normalize_stream_override(
            request.explicit_output_path,
            cwd=request.working_dir,
            fallback=expanded_settings.output,
        ),
        error=_normalize_stream_override(
            request.explicit_error_path,
            cwd=request.working_dir,
            fallback=expanded_settings.error,
        ),
    )


def _normalize_stream_override(
    candidate: Path | None,
    *,
    cwd: Path,
    fallback: str | None,
) -> str | None:
    if candidate is None:
        return fallback
    path = candidate.expanduser()
    if not path.is_absolute():
        path = (cwd / path).resolve(strict=False)
    return str(path.resolve(strict=False))


def _validate_required_env(settings: SlurmSettings) -> None:
    missing = [
        name for name in settings.required_env if not os.environ.get(name, "").strip()
    ]
    if not missing:
        return

    joined = ", ".join(sorted(missing))
    raise RuntimeError(
        "Missing required environment variable(s) for SLURM submit: "
        f"{joined}. Fix: export them before submit or remove `required_env` "
        "from the selected SLURM profile."
    )


def _prepare_stream_output_dirs(
    *,
    settings: SlurmSettings,
    cwd: Path,
    run_id: str,
) -> None:
    created: set[Path] = set()
    for raw in (settings.output, settings.error):
        path = _resolve_stream_path(
            raw,
            cwd=cwd,
            run_id=run_id,
            job_id="slurm-job",
        )
        if path is None:
            continue
        if path.parent in created:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        created.add(path.parent)


def _expand_stream_template(raw: str | None, *, run_id: str) -> str | None:
    if raw is None:
        return None
    return raw.replace("%r", run_id)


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


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


__all__ = [
    "PreparedSlurmSubmit",
    "SlurmSubmitRequest",
    "SlurmSubmitResult",
    "execute_slurm_submit",
    "expand_stream_templates",
    "prepare_slurm_submit",
    "resolve_stream_paths",
    "submit_slurm_job",
]
