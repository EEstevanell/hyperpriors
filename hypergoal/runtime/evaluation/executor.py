"""Execution isolation primitives.

This module implements the Executor system.

Key properties:
- Process isolation by default (spawn start method).
- Robust timeout handling (terminate + kill fallback).
- Best-effort memory limits (Linux-only via `resource.setrlimit`).
"""

from __future__ import annotations

import os
import sys
import traceback
import warnings
from dataclasses import dataclass
from enum import Enum, auto
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from time import perf_counter
from typing import Callable, Generic, Mapping, Protocol, TypeVar, cast

import multiprocessing

from hypergoal.core.pipeline import RaisingStep, raising_step_of
from hypergoal.runtime.execution_policy import (
    ExecutionPolicy,
    apply_execution_policy_env,
)


def _append_pythonwarnings_filter(filter_spec: str) -> None:
    existing = os.environ.get("PYTHONWARNINGS")
    if existing is None:
        os.environ["PYTHONWARNINGS"] = filter_spec
        return
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    if filter_spec in parts:
        return
    os.environ["PYTHONWARNINGS"] = ",".join([*parts, filter_spec])


_append_pythonwarnings_filter(
    "ignore:resource_tracker:UserWarning:multiprocessing.resource_tracker"
)

warnings.filterwarnings(
    "ignore",
    message=r"resource_tracker: There appear to be \d+ leaked semaphore objects to clean up at shutdown",
    category=UserWarning,
)

T = TypeVar("T")


class ExecutionStatus(Enum):
    """Classification of how an execution terminated."""

    SUCCESS = auto()
    TIMEOUT = auto()
    OOM = auto()
    CRASH = auto()
    ERROR = auto()
    REJECTED = auto()


@dataclass(frozen=True, slots=True)
class ExecutionResult(Generic[T]):
    """Result of an isolated execution."""

    status: ExecutionStatus
    value: T | None = None
    error: str | None = None
    error_details: str | None = None
    execution_time_ms: int | None = None
    peak_memory_bytes: int | None = None
    warnings: tuple[str, ...] = ()
    # Pipeline step that raised (in-process ERROR/OOM only); None when no step raised.
    raising_step: RaisingStep | None = None


class Executor(Protocol):
    """Protocol for isolated execution strategies."""

    def execute(
        self,
        fn: Callable[..., T],
        *,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
        timeout: float | None = None,
        memory_limit: int | None = None,
        seed: int | None = None,
        execution_policy: ExecutionPolicy | None = None,
    ) -> ExecutionResult[T]: ...


def _peak_memory_bytes() -> int | None:
    """Return max RSS for the current process, if available."""

    try:
        import resource  # Unix only
    except Exception:  # pragma: no cover - Windows
        return None

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        # On Linux, ru_maxrss is in KiB.
        return int(rss * 1024)
    # On macOS it is already bytes; for other Unix variants it is unspecified.
    if sys.platform == "darwin":
        return int(rss)
    return None


def _memory_limit_warnings(memory_limit: int | None) -> tuple[str, ...]:
    """Return deterministic warnings for memory_limit handling.

    Args:
        memory_limit: Max address space in bytes (Linux only).

    Returns:
        Tuple of warning strings if the limit cannot be applied.
    """

    if memory_limit is None:
        return ()

    if memory_limit <= 0:
        return (f"memory_limit must be positive bytes (got {memory_limit}).",)

    if not sys.platform.startswith("linux"):
        return (
            "memory_limit is only enforced on Linux; ignoring on " f"{sys.platform!r}.",
        )

    return ()


def _apply_memory_limit_in_worker(memory_limit: int | None) -> tuple[str, ...]:
    """Best-effort memory limiting inside a worker process.

    Args:
        memory_limit: Max address space in bytes (Linux only).

    Returns:
        Tuple of warning strings if the limit cannot be applied.
    """

    if memory_limit is None:
        return ()

    warnings = _memory_limit_warnings(memory_limit)
    if warnings:
        return warnings

    if sys.platform.startswith("linux"):
        # RLIMIT_AS is sensitive to current virtual address space mappings (shared libs, etc).
        # If the requested limit is lower than what the interpreter already uses, enforcing it
        # will fail or cause immediate OOM during imports/bytecode compilation.
        #
        # We therefore treat enforcement as best-effort: if the request is clearly below the
        # current VmSize plus headroom, we skip applying the limit instead of hard failing.
        try:
            from pathlib import Path

            status = Path("/proc/self/status").read_text(
                encoding="utf-8", errors="ignore"
            )
            vms_bytes: int | None = None
            for line in status.splitlines():
                if not line.startswith("VmSize:"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    break
                try:
                    vms_kib = int(parts[1])
                except Exception:
                    break
                vms_bytes = int(vms_kib * 1024)
                break
        except Exception:
            vms_bytes = None

        if vms_bytes is not None:
            headroom = 256 * 1024 * 1024  # 256 MiB
            min_required = vms_bytes + headroom
            if memory_limit < min_required:
                return (
                    "memory_limit too low to enforce safely via RLIMIT_AS "
                    f"(requested={memory_limit}, current_vms={vms_bytes}, "
                    f"min_required={min_required}); skipping.",
                )

    try:
        import resource
    except Exception as e:  # pragma: no cover - extremely rare on Linux
        return (f"memory_limit requested, but resource module is unavailable: {e}",)

    try:
        resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
    except Exception as e:  # pragma: no cover - depends on platform limits
        return (f"Failed to set memory limit via setrlimit(RLIMIT_AS): {e}",)

    return ()


def _is_bad_fds_to_keep_error(error: BaseException) -> bool:
    return isinstance(error, ValueError) and "bad value(s) in fds_to_keep" in str(error)


def _ensure_resource_tracker_running() -> None:
    if not sys.platform.startswith(("linux", "darwin")):
        return

    from multiprocessing import resource_tracker

    try:
        resource_tracker.ensure_running()
        return
    except BaseException as error:
        if not _is_bad_fds_to_keep_error(error):
            raise

    with open(os.devnull, "w", encoding="utf-8") as fallback_stderr:
        original_stderr = resource_tracker.sys.stderr
        resource_tracker.sys.stderr = fallback_stderr
        try:
            resource_tracker.ensure_running()
        finally:
            resource_tracker.sys.stderr = original_stderr


def _run_worker(
    *,
    payload: bytes,
    out_conn: Connection,
    memory_limit: int | None,
    log_queue: object | None,
    log_level: int | str,
    seed: int | None,
    execution_policy: ExecutionPolicy | None,
) -> None:
    _redirect_worker_stderr_to_devnull()
    _worker_detach_process_group()

    # Disable nested process-based joblib inside isolated workers unless users explicitly override.
    # This prevents loky semaphore churn/leaks under timeout-heavy search workloads.
    os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

    warnings = _apply_memory_limit_in_worker(memory_limit)
    try:
        apply_execution_policy_env(execution_policy)
    except BaseException as e:
        warnings = warnings + (
            "Failed to configure worker execution policy: " f"{type(e).__name__}: {e}",
        )
    try:
        from hypergoal.runtime.seeding import seed_process

        seed_process(seed)
    except BaseException as e:
        warnings = warnings + (
            "Failed to configure worker RNG seeding: " f"{type(e).__name__}: {e}",
        )
    if log_queue is not None:
        try:
            from hypergoal.observability.logging import (
                LogQueue,
                worker_configure_queue_logging,
            )

            worker_configure_queue_logging(
                cast(LogQueue, log_queue),
                level=log_level,
                capture_warnings=False,
            )
        except BaseException as e:
            warnings = warnings + (
                "Failed to configure worker queue logging: " f"{type(e).__name__}: {e}",
            )
    start = perf_counter()

    try:
        import cloudpickle  # local import: enforce limits before heavy imports
    except BaseException as e:
        result: ExecutionResult[object] = ExecutionResult(
            status=ExecutionStatus.ERROR,
            error=str(e) or type(e).__name__,
            error_details=traceback.format_exc(),
            execution_time_ms=int((perf_counter() - start) * 1000),
            peak_memory_bytes=_peak_memory_bytes(),
            warnings=warnings,
        )
        try:
            out_conn.send(result)
        finally:
            out_conn.close()
        return

    try:
        fn, args, kwargs = cloudpickle.loads(payload)
        if not callable(fn):
            raise TypeError(f"Deserialized fn is not callable (got {type(fn)!r}).")
        if not isinstance(args, tuple):
            raise TypeError(f"Deserialized args must be tuple (got {type(args)!r}).")
        if not isinstance(kwargs, dict):
            raise TypeError(f"Deserialized kwargs must be dict (got {type(kwargs)!r}).")

        value = fn(*args, **kwargs)
        status = ExecutionStatus.SUCCESS
        error = None
        error_details = None
        raising_step: RaisingStep | None = None
    except MemoryError as e:
        status = ExecutionStatus.OOM
        value = None
        error = str(e) or "MemoryError"
        error_details = traceback.format_exc()
        raising_step = raising_step_of(e)
    except BaseException as e:
        status = ExecutionStatus.ERROR
        value = None
        error = str(e) or type(e).__name__
        error_details = traceback.format_exc()
        raising_step = raising_step_of(e)

    end = perf_counter()
    result = ExecutionResult(
        status=status,
        value=value,
        error=error,
        error_details=error_details,
        execution_time_ms=int((end - start) * 1000),
        peak_memory_bytes=_peak_memory_bytes(),
        warnings=warnings,
        raising_step=raising_step,
    )
    try:
        out_conn.send(result)
    except BaseException as e:
        # Most likely a pickling error when sending the value back. Fall back to an ERROR result.
        try:
            out_conn.send(
                ExecutionResult(
                    status=ExecutionStatus.ERROR,
                    value=None,
                    error="Worker result could not be serialized back to the parent.",
                    error_details=traceback.format_exc()
                    + "\n"
                    + f"Secondary error while sending result: {type(e).__name__}: {e}",
                    execution_time_ms=int((end - start) * 1000),
                    peak_memory_bytes=_peak_memory_bytes(),
                    warnings=warnings,
                )
            )
        except BaseException:
            # If even the fallback result cannot be sent, exit silently; the parent will treat this
            # as a crash (no result).
            return
    finally:
        out_conn.close()


def _redirect_worker_stderr_to_devnull() -> None:
    """Silence worker-level stderr FD noise from subprocess descendants.

    Child helper processes (resource_tracker, loky workers) may emit shutdown warnings directly to
    the raw stderr file descriptor, bypassing Python-level redirection in evaluators. We redirect
    fd=2 to `/dev/null` in the worker process; evaluator-level artifact capture still works via
    explicit `redirect_stderr(...)` on `sys.stderr`.
    """

    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, 2)
        finally:
            os.close(devnull_fd)
    except Exception:
        # Best effort only.
        pass


def _worker_detach_process_group() -> None:
    """Start workers as process-group leaders on POSIX.

    This allows timeout cleanup in the parent to terminate all descendants (loky/resource_tracker),
    not only the direct worker PID.
    """

    if os.name != "posix":
        return
    setsid = getattr(os, "setsid", None)
    if not callable(setsid):
        return
    try:
        setsid()
    except Exception:
        # Best effort only; fallback to direct PID terminate/kill behavior.
        pass


def _terminate_process_tree(
    process: BaseProcess,
    *,
    grace_period_s: float,
    force_kill: bool = False,
) -> None:
    """Terminate worker process and descendants, with kill fallback."""

    used_process_group = False
    pid = process.pid
    if os.name == "posix" and pid is not None:
        killpg = getattr(os, "killpg", None)
        if callable(killpg):
            try:
                import signal

                kill_signal = int(signal.SIGKILL) if force_kill else int(signal.SIGTERM)
                killpg(pid, kill_signal)
                used_process_group = True
            except Exception:
                used_process_group = False

    if not used_process_group:
        if force_kill:
            process.kill()
        else:
            process.terminate()

    process.join(timeout=grace_period_s)
    if not process.is_alive():
        return

    if used_process_group and pid is not None:
        try:
            import signal

            killpg = cast(Callable[[int, int], None], getattr(os, "killpg"))
            killpg(pid, int(signal.SIGKILL))
        except Exception:
            process.kill()
    else:
        process.kill()
    process.join()


def _set_child_warning_filter_env() -> Callable[[], None]:
    """Set warning filter env for spawned workers and return restore callback."""

    filter_spec = "ignore:resource_tracker:UserWarning:multiprocessing.resource_tracker"
    existing = os.environ.get("PYTHONWARNINGS")
    if existing is None:
        os.environ["PYTHONWARNINGS"] = filter_spec

        def _restore() -> None:
            os.environ.pop("PYTHONWARNINGS", None)

        return _restore

    if filter_spec in existing:
        return lambda: None

    os.environ["PYTHONWARNINGS"] = f"{existing},{filter_spec}"

    def _restore_existing() -> None:
        os.environ["PYTHONWARNINGS"] = existing

    return _restore_existing


class InlineExecutor:
    """Execute in the same process (debug only; no isolation)."""

    def execute(
        self,
        fn: Callable[..., T],
        *,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
        timeout: float | None = None,
        memory_limit: int | None = None,
        seed: int | None = None,
        execution_policy: ExecutionPolicy | None = None,
    ) -> ExecutionResult[T]:
        _ = timeout
        warnings = (
            ("InlineExecutor does not enforce memory_limit; use ProcessExecutor.",)
            if memory_limit is not None
            else ()
        )
        start = perf_counter()
        try:
            apply_execution_policy_env(execution_policy)
        except BaseException as e:
            warnings = warnings + (
                "InlineExecutor failed to configure execution policy: "
                f"{type(e).__name__}: {e}",
            )
        try:
            from hypergoal.runtime.seeding import seed_process

            seed_process(seed)
        except BaseException as e:
            warnings = warnings + (
                "InlineExecutor failed to configure RNG seeding: "
                f"{type(e).__name__}: {e}",
            )
        try:
            value = fn(*args, **(dict(kwargs) if kwargs is not None else {}))
        except MemoryError as e:
            return ExecutionResult(
                status=ExecutionStatus.OOM,
                error=str(e) or "MemoryError",
                error_details=traceback.format_exc(),
                execution_time_ms=int((perf_counter() - start) * 1000),
                peak_memory_bytes=_peak_memory_bytes(),
                warnings=warnings,
                raising_step=raising_step_of(e),
            )
        except BaseException as e:
            return ExecutionResult(
                status=ExecutionStatus.ERROR,
                error=str(e) or type(e).__name__,
                error_details=traceback.format_exc(),
                execution_time_ms=int((perf_counter() - start) * 1000),
                peak_memory_bytes=_peak_memory_bytes(),
                warnings=warnings,
                raising_step=raising_step_of(e),
            )

        return ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            value=value,
            execution_time_ms=int((perf_counter() - start) * 1000),
            peak_memory_bytes=_peak_memory_bytes(),
            warnings=warnings,
        )


class ProcessExecutor:
    """Execute in an isolated subprocess (spawn)."""

    def __init__(
        self,
        *,
        start_method: str = "spawn",
        terminate_grace_period_s: float = 0.2,
        log_queue: object | None = None,
        log_level: int | str = "INFO",
    ) -> None:
        self._ctx = multiprocessing.get_context(start_method)
        self._terminate_grace_period_s = terminate_grace_period_s
        self._log_queue = log_queue
        self._log_level = log_level

    def execute(
        self,
        fn: Callable[..., T],
        *,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
        timeout: float | None = None,
        memory_limit: int | None = None,
        seed: int | None = None,
        execution_policy: ExecutionPolicy | None = None,
    ) -> ExecutionResult[T]:
        start = perf_counter()
        warnings = _memory_limit_warnings(memory_limit)

        try:
            import cloudpickle
        except BaseException as e:
            return ExecutionResult(
                status=ExecutionStatus.ERROR,
                error=str(e) or type(e).__name__,
                error_details=traceback.format_exc(),
                execution_time_ms=int((perf_counter() - start) * 1000),
                warnings=warnings,
            )

        try:
            payload = cloudpickle.dumps(
                (fn, args, dict(kwargs) if kwargs is not None else {})
            )
        except BaseException as e:
            return ExecutionResult(
                status=ExecutionStatus.ERROR,
                error="Failed to serialize execution payload via cloudpickle.",
                error_details=traceback.format_exc()
                + "\n"
                + f"{type(e).__name__}: {e}",
                execution_time_ms=int((perf_counter() - start) * 1000),
                warnings=warnings,
            )

        # Use a Pipe instead of a Queue to avoid relying on POSIX semaphores (SemLock). Some
        # sandboxed/containerized environments deny semaphore creation, which would make the
        # ProcessExecutor unusable.
        parent_conn, child_conn = self._ctx.Pipe(duplex=False)
        process = _context_process(
            self._ctx,
            target=_run_worker,
            kwargs={
                "payload": payload,
                "out_conn": child_conn,
                "memory_limit": memory_limit,
                "log_queue": self._log_queue,
                "log_level": self._log_level,
                "seed": seed,
                "execution_policy": execution_policy,
            },
        )

        try:
            _ensure_resource_tracker_running()
            restore_env = _set_child_warning_filter_env()
            try:
                process.start()
            finally:
                restore_env()
            # The parent must close its copy of the child end to ensure EOF semantics if the child
            # exits early.
            child_conn.close()
        except BaseException as e:
            try:
                parent_conn.close()
                child_conn.close()
            except BaseException:
                pass
            return ExecutionResult(
                status=ExecutionStatus.ERROR,
                error=str(e) or type(e).__name__,
                error_details=traceback.format_exc(),
                execution_time_ms=int((perf_counter() - start) * 1000),
                warnings=warnings,
            )

        res: ExecutionResult[T] | None = None
        timed_out = False
        try:
            poll_s = 0.05
            if timeout is None:
                while True:
                    if parent_conn.poll(poll_s):
                        res = parent_conn.recv()
                        break
                    if not process.is_alive():
                        break
            else:
                deadline = perf_counter() + timeout
                poll_s = min(poll_s, timeout)
                while True:
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        timed_out = True
                        break
                    if parent_conn.poll(min(poll_s, remaining)):
                        res = parent_conn.recv()
                        break
                    if not process.is_alive():
                        break
        except EOFError:
            # Worker exited without sending a result.
            res = None
        finally:
            try:
                parent_conn.close()
            except BaseException:
                pass

        # If we didn't get a result, decide whether this was a timeout or a crash.
        if res is None:
            process.join(timeout=0)
            if timed_out and process.is_alive():
                _terminate_process_tree(
                    process,
                    grace_period_s=self._terminate_grace_period_s,
                    force_kill=True,
                )
                return ExecutionResult(
                    status=ExecutionStatus.TIMEOUT,
                    error=(
                        f"Timeout after {timeout} seconds."
                        if timeout is not None
                        else None
                    ),
                    execution_time_ms=int((perf_counter() - start) * 1000),
                    warnings=warnings,
                )

            # Worker terminated without producing a result.
            end_ms = int((perf_counter() - start) * 1000)
            if (
                sys.platform.startswith("linux")
                and memory_limit is not None
                and not warnings
                and process.exitcode == -_signal_sigkill()
            ):
                return ExecutionResult(
                    status=ExecutionStatus.OOM,
                    error="Process was killed (possible OOM).",
                    execution_time_ms=end_ms,
                    warnings=warnings,
                )
            return ExecutionResult(
                status=ExecutionStatus.CRASH,
                error=f"Process crashed (exitcode={process.exitcode}).",
                execution_time_ms=end_ms,
                warnings=warnings,
            )

        # Ensure the worker fully terminates (best-effort).
        process.join(timeout=self._terminate_grace_period_s)
        if process.is_alive():
            _terminate_process_tree(
                process,
                grace_period_s=self._terminate_grace_period_s,
            )

        # Merge warnings (parent warnings cover the timeout/no-result path deterministically).
        merged_warnings = warnings + tuple(w for w in res.warnings if w not in warnings)
        return ExecutionResult(
            status=res.status,
            value=res.value,
            error=res.error,
            error_details=res.error_details,
            execution_time_ms=res.execution_time_ms,
            peak_memory_bytes=res.peak_memory_bytes,
            warnings=merged_warnings,
            raising_step=res.raising_step,
        )


def _signal_sigkill() -> int:
    """Return SIGKILL as an int, if available.

    This avoids importing `signal` at module import time on Windows.
    """

    try:
        import signal
    except Exception:  # pragma: no cover - Windows
        return 9
    return int(getattr(signal, "SIGKILL", 9))


def _context_process(
    ctx: object,
    *,
    target: Callable[..., object],
    kwargs: Mapping[str, object],
) -> BaseProcess:
    process_factory = getattr(ctx, "Process", None)
    if process_factory is None or not callable(process_factory):
        raise TypeError(
            "multiprocessing context does not expose a callable Process factory."
        )
    process = cast(
        Callable[..., BaseProcess],
        process_factory,
    )(target=target, kwargs=dict(kwargs))
    return process
