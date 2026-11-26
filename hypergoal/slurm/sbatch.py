"""SLURM sbatch rendering and submission helpers."""

from __future__ import annotations

from collections.abc import Sequence
import shlex
import subprocess

from hypergoal.runtime.execution_policy import (
    ENV_DEVICE_POLICY,
    ENV_ENFORCE_VISIBLE_DEVICES,
    ENV_VISIBLE_DEVICES,
)
from hypergoal.slurm.models import SlurmSettings


class SbatchRuntimeError(RuntimeError):
    """Raised when sbatch command execution fails."""


def build_sbatch_command(
    settings: SlurmSettings,
    command: Sequence[str],
    *,
    job_name: str | None,
) -> list[str]:
    """Build deterministic `sbatch --parsable` tokens for one payload command."""

    if not command:
        raise SbatchRuntimeError("Payload command cannot be empty.")

    tokens = [
        "sbatch",
        "--parsable",
        "--partition",
        settings.partition,
        "--time",
        settings.time,
        "--mem",
        settings.memory,
        "--gpus",
        str(settings.gpus),
        "--cpus-per-task",
        str(settings.cpus_per_task),
        "--nodes",
        str(settings.nodes),
        "--ntasks-per-node",
        str(settings.ntasks_per_node),
    ]

    if job_name is not None:
        tokens.extend(["--job-name", job_name])
    if settings.qos is not None:
        tokens.extend(["--qos", settings.qos])
    if settings.account is not None:
        tokens.extend(["--account", settings.account])
    if settings.constraint is not None:
        tokens.extend(["--constraint", settings.constraint])
    if settings.nodelist is not None:
        tokens.extend(["--nodelist", settings.nodelist])
    if settings.output is not None:
        tokens.extend(["--output", settings.output])
    if settings.error is not None:
        tokens.extend(["--error", settings.error])

    payload = _payload_command(settings=settings, command=command)
    tokens.extend(["--wrap", shlex.join(payload)])
    return tokens


def submit_sbatch(tokens: Sequence[str]) -> str:
    """Execute `sbatch` and return parsed job id."""

    try:
        completed = subprocess.run(
            list(tokens),
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise SbatchRuntimeError(
            "SLURM command `sbatch` is unavailable on this host."
        ) from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise SbatchRuntimeError(f"sbatch submission failed: {detail}")

    token = completed.stdout.strip()
    if not token:
        raise SbatchRuntimeError("sbatch returned empty output with --parsable.")

    job_id = token.split(";", 1)[0].strip()
    if not job_id:
        raise SbatchRuntimeError(
            f"Unable to parse job id from sbatch output: {token!r}."
        )
    return job_id


def _payload_command(settings: SlurmSettings, command: Sequence[str]) -> list[str]:
    target: list[str]
    if settings.conda_env is not None:
        target = ["-n", settings.conda_env]
    elif settings.conda_prefix is not None:
        target = ["-p", settings.conda_prefix]
    else:
        raise SbatchRuntimeError(
            "Invalid SLURM settings: exactly one of conda_env or conda_prefix must be set."
        )

    payload: list[str] = [settings.conda_executable, "run", *target, *command]
    env_tokens = _execution_policy_env_tokens(settings)
    env_tokens.append("PYTHONNOUSERSITE=1")
    return ["env", *env_tokens, *payload]


def _execution_policy_env_tokens(settings: SlurmSettings) -> list[str]:
    tokens: list[str] = []
    device_policy = settings.device_policy
    if device_policy is None and settings.gpus > 0:
        device_policy = "cuda"
    if device_policy is not None:
        tokens.append(f"{ENV_DEVICE_POLICY}={device_policy}")
    if settings.visible_devices is not None:
        visible = ",".join(str(int(value)) for value in settings.visible_devices)
        tokens.append(f"{ENV_VISIBLE_DEVICES}={visible}")
    if settings.enforce_visible_devices:
        tokens.append(f"{ENV_ENFORCE_VISIBLE_DEVICES}=1")
    elif device_policy is not None or settings.visible_devices is not None:
        tokens.append(f"{ENV_ENFORCE_VISIBLE_DEVICES}=0")
    return tokens
