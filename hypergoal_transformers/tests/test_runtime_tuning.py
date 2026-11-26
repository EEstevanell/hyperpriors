from __future__ import annotations

from types import SimpleNamespace

import pytest

from hypergoal_transformers.shared.runtime_tuning import (
    resolved_allocated_cpu_count,
    resolved_loader_runtime_policy,
    resolved_loader_num_workers,
    resolved_pad_to_multiple_of,
)


def test_resolved_allocated_cpu_count_prefers_slurm_cpus_per_task() -> None:
    resolved = resolved_allocated_cpu_count(
        env={"SLURM_CPUS_PER_TASK": "8"},
        cpu_count_getter=lambda: 32,
    )

    assert resolved == 8


def test_resolved_allocated_cpu_count_falls_back_to_os_cpu_count() -> None:
    resolved = resolved_allocated_cpu_count(
        env={},
        cpu_count_getter=lambda: 12,
    )

    assert resolved == 12


def test_resolved_allocated_cpu_count_defaults_to_one_when_unknown() -> None:
    resolved = resolved_allocated_cpu_count(
        env={},
        cpu_count_getter=lambda: None,
    )

    assert resolved == 1


def test_resolved_allocated_cpu_count_rejects_invalid_slurm_value() -> None:
    with pytest.raises(ValueError, match="SLURM_CPUS_PER_TASK"):
        resolved_allocated_cpu_count(
            env={"SLURM_CPUS_PER_TASK": "many"},
            cpu_count_getter=lambda: 32,
        )


def test_resolved_loader_num_workers_caps_at_four() -> None:
    resolved = resolved_loader_num_workers(
        env={"SLURM_CPUS_PER_TASK": "8"},
        cpu_count_getter=lambda: 32,
    )

    assert resolved == 4


def test_resolved_loader_runtime_policy_for_cuda_enables_prefetching() -> None:
    device = SimpleNamespace(type="cuda")

    policy = resolved_loader_runtime_policy(
        device,
        env={"SLURM_CPUS_PER_TASK": "8"},
        cpu_count_getter=lambda: 32,
    )

    assert policy.pin_memory is True
    assert policy.num_workers == 4
    assert policy.persistent_workers is True
    assert policy.prefetch_factor == 2


def test_resolved_pad_to_multiple_of_uses_tensor_core_friendly_value() -> None:
    device = SimpleNamespace(type="cuda")

    assert resolved_pad_to_multiple_of(device=device, resource_mode="fp16") == 8
    assert resolved_pad_to_multiple_of(device=device, resource_mode="bf16") == 8
    assert resolved_pad_to_multiple_of(device=device, resource_mode="fp32") is None


def test_resolved_pad_to_multiple_of_disables_padding_multiple_on_cpu() -> None:
    device = SimpleNamespace(type="cpu")

    assert resolved_pad_to_multiple_of(device=device, resource_mode="fp16") is None
