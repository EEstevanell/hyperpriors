from __future__ import annotations

from types import SimpleNamespace

import pytest

from hypergoal.runtime.execution_policy import (
    ENV_DEVICE_POLICY,
    ENV_VISIBLE_DEVICES,
    ExecutionPolicy,
    ExecutionPolicyError,
    apply_execution_policy_env,
    resolve_execution_policy,
)


def test_apply_execution_policy_env_exports_hypergoal_owned_variables() -> None:
    env: dict[str, str] = {}

    apply_execution_policy_env(
        ExecutionPolicy(
            device_policy="cuda",
            visible_devices=(2, 5),
            enforce_visible_devices=True,
        ),
        env=env,
    )

    assert env["HYPERGOAL_DEVICE_POLICY"] == "cuda"
    assert env["HYPERGOAL_VISIBLE_DEVICES"] == "2,5"
    assert env["HYPERGOAL_ENFORCE_VISIBLE_DEVICES"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "2,5"


def test_resolve_execution_policy_prefers_explicit_config_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_DEVICE_POLICY, "cpu")
    monkeypatch.setenv(ENV_VISIBLE_DEVICES, "0,1")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        "hypergoal.runtime.execution_policy._load_torch",
        lambda: fake_torch,
    )

    resolved = resolve_execution_policy(
        ExecutionPolicy(device_policy="cuda:1", visible_devices=(4, 6))
    )

    assert resolved.requested_device_policy == "cuda:1"
    assert resolved.resolved_torch_device == "cuda:1"
    assert resolved.visible_devices == (4, 6)


def test_resolve_execution_policy_rejects_out_of_range_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        "hypergoal.runtime.execution_policy._load_torch",
        lambda: fake_torch,
    )

    with pytest.raises(
        ExecutionPolicyError,
        match="outside the visible-device set",
    ):
        resolve_execution_policy(ExecutionPolicy(device_policy="cuda:1"))
