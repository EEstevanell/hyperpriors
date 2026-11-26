"""Queue-based logging wiring compatible with `multiprocessing` spawn."""

from __future__ import annotations

import logging
import os
import queue as queue_module
from dataclasses import dataclass
from logging.handlers import QueueHandler, QueueListener
from multiprocessing.connection import Connection
from typing import Protocol, Sequence


class LogQueue(Protocol):
    """Minimal queue interface required by QueueHandler/QueueListener."""

    def put_nowait(self, obj: object) -> None: ...
    def put(self, obj: object) -> None: ...
    def get(self, block: bool = True, timeout: float | None = None) -> object: ...


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    if not isinstance(level, str):
        raise TypeError(f"level must be int or str (got {type(level)!r}).")
    mapping = logging.getLevelNamesMapping()
    resolved = mapping.get(level.upper())
    if resolved is None:
        raise ValueError(f"Unknown log level: {level!r}.")
    return int(resolved)


_CORRELATION_FIELDS: tuple[str, ...] = (
    "evaluation_id",
    "evaluation_seq",
    "run_id",
    "generation",
    "pipeline_hash",
    "source",
    "status",
)


@dataclass(frozen=True, slots=True)
class PipeLogQueue:
    """A LogQueue backed by an OS pipe (no SemLock/semaphores).

    This is compatible with environments that deny `multiprocessing` semaphores, where
    `multiprocessing.Queue` / `SimpleQueue` may fail to initialize.

    Note:
        This queue is best suited for a single worker at a time. For multi-worker,
        prefer a real `multiprocessing.Queue` (when available) or a dedicated multiplexer.
    """

    recv_conn: Connection
    send_conn: Connection

    def put_nowait(self, obj: object) -> None:
        self.send_conn.send(obj)

    def put(self, obj: object) -> None:
        self.send_conn.send(obj)

    def get(self, block: bool = True, timeout: float | None = None) -> object:
        if not block:
            if not self.recv_conn.poll(0.0):
                raise queue_module.Empty
            return self.recv_conn.recv()

        if timeout is None:
            return self.recv_conn.recv()

        if not self.recv_conn.poll(timeout):
            raise queue_module.Empty
        return self.recv_conn.recv()


def create_pipe_log_queue(*, start_method: str = "spawn") -> PipeLogQueue:
    """Create a PipeLogQueue using the requested multiprocessing start method."""

    import multiprocessing

    ctx = multiprocessing.get_context(start_method)
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    return PipeLogQueue(recv_conn=recv_conn, send_conn=send_conn)


@dataclass(frozen=True, slots=True)
class CorrelationFilter(logging.Filter):
    """Ensure LogRecords expose stable correlation attributes.

    The intent is to make formatting and downstream processing safe: formatters can always
    assume these attributes exist on LogRecord instances. Values may be `None` if unknown.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        for name in _CORRELATION_FIELDS:
            if not hasattr(record, name):
                setattr(record, name, None)

        # Best-effort fill for evaluation correlation in worker processes.
        if getattr(record, "evaluation_id", None) is None:
            eval_id = os.environ.get("HYPERGOAL_EVAL_ID")
            if eval_id:
                setattr(record, "evaluation_id", eval_id)

        if not hasattr(record, "worker_pid"):
            setattr(record, "worker_pid", os.getpid())

        return True


def setup_logging(
    *,
    level: int | str = "INFO",
    handlers: Sequence[logging.Handler] | None = None,
    capture_warnings: bool = True,
) -> list[logging.Handler]:
    """Configure parent-process logging with stable conventions.

    Returns:
        The list of handlers installed on the root logger.
    """

    resolved_level = _resolve_level(level)
    root = logging.getLogger()
    root.setLevel(resolved_level)

    if capture_warnings:
        logging.captureWarnings(True)

    if handlers is None:
        handler = logging.StreamHandler()
        fmt = (
            "%(asctime)s %(levelname)s %(name)s "
            "eval=%(evaluation_id)s run=%(run_id)s gen=%(generation)s "
            "%(message)s"
        )
        handler.setFormatter(logging.Formatter(fmt))
        handlers = [handler]

    filt = CorrelationFilter()

    # Replace handlers to keep configuration deterministic.
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in handlers:
        h.addFilter(filt)
        root.addHandler(h)

    return list(handlers)


def start_queue_listener(
    queue: LogQueue,
    *,
    handlers: Sequence[logging.Handler],
    respect_handler_level: bool = True,
) -> QueueListener:
    """Start a QueueListener in the parent process."""

    listener = QueueListener(
        queue, *handlers, respect_handler_level=respect_handler_level
    )
    listener.start()
    return listener


def worker_configure_queue_logging(
    queue: LogQueue,
    *,
    level: int | str = "INFO",
    capture_warnings: bool = True,
) -> None:
    """Configure worker-process logging to emit records via a queue.

    This function is designed to be called inside a spawned process before heavy imports.
    """

    resolved_level = _resolve_level(level)
    root = logging.getLogger()

    # Clear any inherited handlers (spawn should not inherit, but be defensive).
    for h in list(root.handlers):
        root.removeHandler(h)

    root.setLevel(resolved_level)
    handler = QueueHandler(queue)
    handler.addFilter(CorrelationFilter())
    root.addHandler(handler)

    if capture_warnings:
        logging.captureWarnings(True)
