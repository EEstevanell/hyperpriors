"""Run-scoped queue logging setup helpers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from logging.handlers import QueueListener
from typing import Sequence

from hypergoal.observability.logging import (
    CorrelationFilter,
    LogQueue,
    create_pipe_log_queue,
    start_queue_listener,
)

_THIRD_PARTY_NOISY_LOGGERS: tuple[str, ...] = (
    "sklearn",
    "nltk",
    "numpy",
    "scipy",
    "joblib",
    "threadpoolctl",
    "transformers",
    "datasets",
    "huggingface_hub",
    "httpx",
    "httpcore",
    "urllib3",
    "accelerate",
    "peft",
    "torch",
)


class _SuppressNoisyLogsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        name = record.name
        for prefix in _THIRD_PARTY_NOISY_LOGGERS:
            if name == prefix or name.startswith(prefix + "."):
                return False
        return True


def resolve_log_level(level: int | str) -> int:
    """Resolve an int/string logging level into stdlib numeric form."""

    if isinstance(level, int):
        return int(level)
    if not isinstance(level, str):
        raise TypeError(f"log level must be int or str (got {type(level)!r}).")
    mapping = logging.getLevelNamesMapping()
    resolved = mapping.get(level.upper())
    if resolved is None:
        raise ValueError(f"Unknown log level: {level!r}.")
    return int(resolved)


def _set_logger_levels(names: Sequence[str], *, level: int) -> dict[str, int]:
    previous: dict[str, int] = {}
    for name in names:
        logger = logging.getLogger(name)
        previous[name] = logger.level
        logger.setLevel(level)
    return previous


def _restore_logger_levels(previous: dict[str, int]) -> None:
    for name, level in previous.items():
        logging.getLogger(name).setLevel(level)


@dataclass(slots=True)
class RunConsoleLoggingSession:
    """Queue-backed run console logging with deterministic teardown."""

    level: int
    log_queue: LogQueue
    _listener: QueueListener
    _handler: logging.Handler
    _root_logger: logging.Logger
    _hypergoal_logger: logging.Logger
    _previous_hypergoal_level: int
    _previous_noisy_levels: dict[str, int]
    _closed: bool = False

    @classmethod
    def start(cls, *, level: int | str) -> "RunConsoleLoggingSession":
        resolved_level = resolve_log_level(level)
        log_queue = create_pipe_log_queue()

        console_handler = logging.StreamHandler()
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(
            logging.Formatter(
                (
                    "%(asctime)s %(levelname)s %(name)s "
                    "run=%(run_id)s gen=%(generation)s eval=%(evaluation_id)s "
                    "status=%(status)s %(message)s"
                )
            )
        )
        console_handler.addFilter(CorrelationFilter())
        console_handler.addFilter(_SuppressNoisyLogsFilter())

        listener = start_queue_listener(log_queue, handlers=[console_handler])

        root_logger = logging.getLogger()
        root_logger.addHandler(console_handler)
        hypergoal_logger = logging.getLogger("hypergoal")
        previous_hypergoal_level = hypergoal_logger.level
        hypergoal_logger.setLevel(resolved_level)
        previous_noisy_levels = _set_logger_levels(
            _THIRD_PARTY_NOISY_LOGGERS,
            level=logging.CRITICAL,
        )

        return cls(
            level=resolved_level,
            log_queue=log_queue,
            _listener=listener,
            _handler=console_handler,
            _root_logger=root_logger,
            _hypergoal_logger=hypergoal_logger,
            _previous_hypergoal_level=previous_hypergoal_level,
            _previous_noisy_levels=previous_noisy_levels,
        )

    def close(self) -> None:
        if self._closed:
            return

        _restore_logger_levels(self._previous_noisy_levels)
        self._hypergoal_logger.setLevel(self._previous_hypergoal_level)
        self._root_logger.removeHandler(self._handler)
        self._listener.stop()
        self._handler.close()
        _close_log_queue(self.log_queue)
        self._closed = True


def _close_log_queue(queue: LogQueue) -> None:
    """Best-effort close for queue-backed logging transports."""

    close = getattr(queue, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass

    # PipeLogQueue exposes explicit endpoints; close them deterministically.
    for attr in ("recv_conn", "send_conn"):
        conn = getattr(queue, attr, None)
        if conn is None:
            continue
        close_conn = getattr(conn, "close", None)
        if not callable(close_conn):
            continue
        try:
            close_conn()
        except Exception:
            pass
