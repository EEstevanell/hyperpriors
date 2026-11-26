import os
import random
import sys
import time

import pytest

PROCESS_EXECUTOR_GENERAL_TIMEOUT_S = 20.0


def _sleep_long() -> None:
    time.sleep(10.0)


def _raise_value_error() -> None:
    raise ValueError("boom")


def _hard_exit() -> None:
    os._exit(1)  # noqa: S606


def _noop() -> None:
    return None


def _read_joblib_multiprocessing_env() -> str | None:
    return os.environ.get("JOBLIB_MULTIPROCESSING")


def _sample_python_global_rng() -> tuple[float, float, str | None, str | None]:
    return (
        random.random(),
        random.random(),
        os.environ.get("HYPERGOAL_SEED"),
        os.environ.get("PYTHONHASHSEED"),
    )


def _sample_numpy_global_rng() -> tuple[float, float, float]:
    import numpy as np

    values = np.random.random(3)
    return tuple(float(value) for value in values.tolist())


def _sample_torch_global_rng() -> tuple[float, float, float]:
    import torch

    values = torch.rand(3)
    return tuple(float(value) for value in values.tolist())


def _read_execution_policy_env() -> tuple[str | None, str | None, str | None]:
    return (
        os.environ.get("HYPERGOAL_DEVICE_POLICY"),
        os.environ.get("HYPERGOAL_VISIBLE_DEVICES"),
        os.environ.get("HYPERGOAL_ENFORCE_VISIBLE_DEVICES"),
    )


def test_process_executor_timeout() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result = executor.execute(_sleep_long, timeout=0.05)
    assert result.status is ExecutionStatus.TIMEOUT


def test_process_executor_supports_non_importable_callables_via_cloudpickle() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()

    def make_adder(x: int):
        def add(y: int) -> int:
            return x + y

        return add

    res = executor.execute(
        make_adder(3),
        args=(4,),
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
    )
    assert res.status is ExecutionStatus.SUCCESS
    assert res.value == 7


def test_process_executor_captures_exceptions() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result = executor.execute(
        _raise_value_error, timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S
    )
    assert result.status is ExecutionStatus.ERROR
    assert result.error is not None and "boom" in result.error
    assert result.error_details is not None and "ValueError" in result.error_details


def test_process_executor_captures_crash() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result = executor.execute(_hard_exit, timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S)
    assert result.status is ExecutionStatus.CRASH


def test_process_executor_memory_limit_is_best_effort() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result = executor.execute(
        _noop,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        memory_limit=1024 * 1024,
    )
    assert result.status is ExecutionStatus.SUCCESS
    if sys.platform.startswith("linux"):
        assert "ignoring" not in " ".join(result.warnings)
    else:
        assert "ignoring" in " ".join(result.warnings)


def test_process_executor_disables_nested_joblib_multiprocessing_by_default() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result = executor.execute(
        _read_joblib_multiprocessing_env,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
    )
    assert result.status is ExecutionStatus.SUCCESS
    assert result.value == "0"


def test_process_executor_reuses_seed_for_python_global_rng() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result1 = executor.execute(
        _sample_python_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result2 = executor.execute(
        _sample_python_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result3 = executor.execute(
        _sample_python_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=456,
    )
    assert result1.status is ExecutionStatus.SUCCESS
    assert result2.status is ExecutionStatus.SUCCESS
    assert result3.status is ExecutionStatus.SUCCESS
    assert result1.value == result2.value
    assert result1.value != result3.value
    assert result1.value is not None
    assert result1.value[2] == "123"
    assert result1.value[3] == "123"


def test_process_executor_reuses_seed_for_numpy_global_rng() -> None:
    pytest.importorskip("numpy")

    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result1 = executor.execute(
        _sample_numpy_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result2 = executor.execute(
        _sample_numpy_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result3 = executor.execute(
        _sample_numpy_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=456,
    )
    assert result1.status is ExecutionStatus.SUCCESS
    assert result2.status is ExecutionStatus.SUCCESS
    assert result3.status is ExecutionStatus.SUCCESS
    assert result1.value == result2.value
    assert result1.value != result3.value


def test_process_executor_reuses_seed_for_torch_global_rng() -> None:
    pytest.importorskip("torch")

    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    executor = ProcessExecutor()
    result1 = executor.execute(
        _sample_torch_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result2 = executor.execute(
        _sample_torch_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=123,
    )
    result3 = executor.execute(
        _sample_torch_global_rng,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        seed=456,
    )
    assert result1.status is ExecutionStatus.SUCCESS
    assert result2.status is ExecutionStatus.SUCCESS
    assert result3.status is ExecutionStatus.SUCCESS
    assert result1.value == result2.value
    assert result1.value != result3.value


def test_process_executor_applies_execution_policy_env() -> None:
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor
    from hypergoal.runtime.execution_policy import ExecutionPolicy

    executor = ProcessExecutor()
    result = executor.execute(
        _read_execution_policy_env,
        timeout=PROCESS_EXECUTOR_GENERAL_TIMEOUT_S,
        execution_policy=ExecutionPolicy(
            device_policy="cpu",
            visible_devices=(1, 3),
            enforce_visible_devices=True,
        ),
    )
    assert result.status is ExecutionStatus.SUCCESS
    assert result.value == ("cpu", "1,3", "1")


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")),
    reason="resource tracker path is POSIX-specific",
)
def test_ensure_resource_tracker_running_recovers_bad_fds(monkeypatch) -> None:
    from multiprocessing import resource_tracker

    from hypergoal.runtime.evaluation import executor as executor_module

    calls: list[object] = []

    def _fake_ensure_running() -> None:
        calls.append(resource_tracker.sys.stderr)
        if len(calls) == 1:
            raise ValueError("bad value(s) in fds_to_keep")

    monkeypatch.setattr(resource_tracker, "ensure_running", _fake_ensure_running)

    executor_module._ensure_resource_tracker_running()

    assert len(calls) == 2
    assert calls[0] is sys.stderr
    assert calls[1] is not sys.stderr


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")),
    reason="resource tracker path is POSIX-specific",
)
def test_ensure_resource_tracker_running_reraises_unrelated_error(
    monkeypatch,
) -> None:
    from multiprocessing import resource_tracker

    from hypergoal.runtime.evaluation import executor as executor_module

    def _fake_ensure_running() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(resource_tracker, "ensure_running", _fake_ensure_running)

    with pytest.raises(RuntimeError, match="boom"):
        executor_module._ensure_resource_tracker_running()
