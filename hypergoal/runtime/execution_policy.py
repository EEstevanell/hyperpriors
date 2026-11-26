"""Runtime-owned execution policy helpers.

This module centralizes device-policy transport and resolution for isolated workers.
Transformer wrappers must consume execution policy through this module instead of reading
environment variables directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os

ENV_DEVICE_POLICY = "HYPERGOAL_DEVICE_POLICY"
ENV_VISIBLE_DEVICES = "HYPERGOAL_VISIBLE_DEVICES"
ENV_ENFORCE_VISIBLE_DEVICES = "HYPERGOAL_ENFORCE_VISIBLE_DEVICES"

_CPU_PIPELINE_DEVICE = -1
_MPS_PIPELINE_DEVICE = "mps"


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """Requested runtime execution policy.

    `visible_devices` refers to physical GPU ids that should be exported through
    `CUDA_VISIBLE_DEVICES` when `enforce_visible_devices=True`.
    """

    device_policy: str = "auto"
    visible_devices: tuple[int, ...] | None = None
    enforce_visible_devices: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedExecutionPolicy:
    """Resolved single-device execution policy for the current process."""

    requested_device_policy: str
    resolved_device_kind: str
    resolved_torch_device: str
    resolved_pipeline_device: int | str
    visible_devices: tuple[int, ...] | None


class ExecutionPolicyError(ValueError):
    """Raised when the requested execution policy cannot be satisfied."""


def apply_execution_policy_env(
    policy: ExecutionPolicy | None,
    *,
    env: dict[str, str] | None = None,
) -> None:
    """Export HyperGOAL-owned execution-policy environment variables.

    When `enforce_visible_devices=True`, this also updates `CUDA_VISIBLE_DEVICES` before any Torch
    import in the current process so CUDA visibility matches the requested policy.
    """

    if policy is None:
        return

    target = os.environ if env is None else env
    target[ENV_DEVICE_POLICY] = str(policy.device_policy)

    if policy.visible_devices is None:
        target.pop(ENV_VISIBLE_DEVICES, None)
    else:
        visible = ",".join(str(int(value)) for value in policy.visible_devices)
        target[ENV_VISIBLE_DEVICES] = visible
        if policy.enforce_visible_devices:
            target["CUDA_VISIBLE_DEVICES"] = visible

    target[ENV_ENFORCE_VISIBLE_DEVICES] = (
        "1" if bool(policy.enforce_visible_devices) else "0"
    )


def resolve_execution_policy(
    policy: ExecutionPolicy | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ResolvedExecutionPolicy:
    """Resolve device placement for the current process.

    Precedence is:
    1. explicit runtime config
    2. HyperGOAL execution-policy environment variables
    3. auto-detection
    """

    env_map = os.environ if env is None else env
    requested = (
        policy.device_policy
        if policy is not None
        else str(env_map.get(ENV_DEVICE_POLICY, "auto") or "auto")
    )
    visible_devices = (
        policy.visible_devices
        if policy is not None and policy.visible_devices is not None
        else _parse_visible_devices_env(env_map.get(ENV_VISIBLE_DEVICES))
    )
    return _resolve_requested_policy(
        requested=requested, visible_devices=visible_devices
    )


def _resolve_requested_policy(
    *,
    requested: str,
    visible_devices: tuple[int, ...] | None,
) -> ResolvedExecutionPolicy:
    requested_value = str(requested).strip() or "auto"

    if requested_value == "cpu":
        return ResolvedExecutionPolicy(
            requested_device_policy=requested_value,
            resolved_device_kind="cpu",
            resolved_torch_device="cpu",
            resolved_pipeline_device=_CPU_PIPELINE_DEVICE,
            visible_devices=visible_devices,
        )

    torch = _load_torch()
    cuda_available = bool(getattr(torch.cuda, "is_available", lambda: False)())
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    mps_available = bool(getattr(mps, "is_available", lambda: False)())

    if requested_value == "auto":
        if cuda_available:
            return _resolve_cuda_policy(
                requested_device_policy=requested_value,
                requested_index=0,
                visible_devices=visible_devices,
                torch=torch,
            )
        if mps_available:
            return ResolvedExecutionPolicy(
                requested_device_policy=requested_value,
                resolved_device_kind="mps",
                resolved_torch_device="mps",
                resolved_pipeline_device=_MPS_PIPELINE_DEVICE,
                visible_devices=visible_devices,
            )
        return ResolvedExecutionPolicy(
            requested_device_policy=requested_value,
            resolved_device_kind="cpu",
            resolved_torch_device="cpu",
            resolved_pipeline_device=_CPU_PIPELINE_DEVICE,
            visible_devices=visible_devices,
        )

    if requested_value == "mps":
        if not mps_available:
            raise ExecutionPolicyError(
                "Requested device_policy='mps' but MPS is unavailable on this host."
            )
        return ResolvedExecutionPolicy(
            requested_device_policy=requested_value,
            resolved_device_kind="mps",
            resolved_torch_device="mps",
            resolved_pipeline_device=_MPS_PIPELINE_DEVICE,
            visible_devices=visible_devices,
        )

    if requested_value == "cuda":
        return _resolve_cuda_policy(
            requested_device_policy=requested_value,
            requested_index=0,
            visible_devices=visible_devices,
            torch=torch,
        )

    if requested_value.startswith("cuda:"):
        suffix = requested_value.split(":", 1)[1].strip()
        try:
            requested_index = int(suffix)
        except ValueError as exc:
            raise ExecutionPolicyError(
                "Invalid device policy. Expected 'cuda:N' with an integer device index."
            ) from exc
        return _resolve_cuda_policy(
            requested_device_policy=requested_value,
            requested_index=requested_index,
            visible_devices=visible_devices,
            torch=torch,
        )

    raise ExecutionPolicyError(
        "Unsupported device policy. Expected one of 'auto', 'cpu', 'mps', 'cuda', or 'cuda:N'."
    )


def _resolve_cuda_policy(
    *,
    requested_device_policy: str,
    requested_index: int,
    visible_devices: tuple[int, ...] | None,
    torch,
) -> ResolvedExecutionPolicy:
    if requested_index < 0:
        raise ExecutionPolicyError("CUDA device index must be a non-negative integer.")
    if not bool(getattr(torch.cuda, "is_available", lambda: False)()):
        raise ExecutionPolicyError(
            f"Requested device_policy={requested_device_policy!r} but CUDA is unavailable on this host."
        )

    visible_count = int(getattr(torch.cuda, "device_count", lambda: 0)())
    if requested_index >= visible_count:
        visible_hint = (
            f" visible_devices={visible_devices!r}"
            if visible_devices is not None
            else ""
        )
        raise ExecutionPolicyError(
            "Requested CUDA device is outside the visible-device set for this process."
            f" Requested index={requested_index}, visible_count={visible_count}.{visible_hint}"
        )

    return ResolvedExecutionPolicy(
        requested_device_policy=requested_device_policy,
        resolved_device_kind="cuda",
        resolved_torch_device=f"cuda:{requested_index}",
        resolved_pipeline_device=requested_index,
        visible_devices=visible_devices,
    )


def _parse_visible_devices_env(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    values: list[int] = []
    for token in text.split(","):
        stripped = token.strip()
        if not stripped:
            continue
        try:
            value = int(stripped)
        except ValueError as exc:
            raise ExecutionPolicyError(
                f"Invalid {ENV_VISIBLE_DEVICES} value {raw!r}. Expected comma-separated integers."
            ) from exc
        if value < 0:
            raise ExecutionPolicyError(
                f"Invalid {ENV_VISIBLE_DEVICES} value {raw!r}. Device ids must be >= 0."
            )
        values.append(value)
    return tuple(values) if values else None


def _load_torch():
    try:
        import torch

        return torch
    except Exception as exc:
        raise ExecutionPolicyError(
            "Torch is required to resolve non-CPU execution policy on this host."
        ) from exc
