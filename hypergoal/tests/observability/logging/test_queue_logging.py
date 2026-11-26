from __future__ import annotations

import logging
import os
import time

SPAWN_JOIN_TIMEOUT_S = 10.0


class _ListHandler(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.NOTSET)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


def _spawn_worker_emit_one(queue) -> None:  # noqa: ANN001
    from hypergoal.observability.logging import worker_configure_queue_logging

    os.environ["HYPERGOAL_EVAL_ID"] = "eval-spawn-1"
    worker_configure_queue_logging(queue, level="INFO")
    logging.getLogger("hypergoal.runtime.evaluation").info("worker_event")


def _log_in_executor() -> None:
    logging.getLogger("hypergoal.runtime.evaluation").info(
        "executor_event",
        extra={"evaluation_id": "eval-exec-1"},
    )


def _wait_for_records(
    records: list[logging.LogRecord], *, timeout_s: float = 2.0
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if records:
            return
        time.sleep(0.01)


def test_queue_logging_captures_worker_logs_under_spawn() -> None:
    import multiprocessing

    from hypergoal.observability.logging import (
        create_pipe_log_queue,
        start_queue_listener,
    )

    records: list[logging.LogRecord] = []
    q = create_pipe_log_queue()
    listener = start_queue_listener(q, handlers=[_ListHandler(records)])

    try:
        ctx = multiprocessing.get_context("spawn")
        p = ctx.Process(target=_spawn_worker_emit_one, args=(q,))
        p.start()
        p.join(timeout=SPAWN_JOIN_TIMEOUT_S)
        if p.is_alive():
            p.terminate()
            p.join(timeout=1.0)
            raise AssertionError(
                "spawn log worker did not exit before the test timeout "
                f"({SPAWN_JOIN_TIMEOUT_S}s); exitcode={p.exitcode!r}"
            )
        assert p.exitcode == 0

        _wait_for_records(records)
        assert records
        r0 = records[0]
        assert getattr(r0, "evaluation_id") == "eval-spawn-1"
        assert getattr(r0, "worker_pid") is not None
    finally:
        listener.stop()


def test_process_executor_queue_logging_integration() -> None:
    from hypergoal.observability.logging import (
        create_pipe_log_queue,
        start_queue_listener,
    )
    from hypergoal.runtime.evaluation import ExecutionStatus, ProcessExecutor

    records: list[logging.LogRecord] = []
    q = create_pipe_log_queue()
    listener = start_queue_listener(q, handlers=[_ListHandler(records)])

    try:
        executor = ProcessExecutor(log_queue=q, log_level="INFO")
        res = executor.execute(_log_in_executor, timeout=5.0)
        assert res.status is ExecutionStatus.SUCCESS

        _wait_for_records(records)
        assert any(getattr(r, "evaluation_id", None) == "eval-exec-1" for r in records)
    finally:
        listener.stop()
