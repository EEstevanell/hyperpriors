"""Thread-safe runtime bus with single-consumer sequencing semantics."""

from __future__ import annotations

import queue
from threading import Lock
from typing import Final

from hypergoal.observability.search_runtime.messages import (
    RuntimeMessage,
    SequencedMessage,
)


class RuntimeBus:
    """MPSC runtime bus.

    Producers publish unordered messages from multiple threads.
    Exactly one consumer should call ``consume``; runtime sequence numbers are
    assigned there to enforce total ordering in reducer application.
    """

    _EMPTY: Final[float] = 0.0

    def __init__(self) -> None:
        self._queue: queue.Queue[RuntimeMessage] = queue.Queue()
        self._runtime_seq = 0
        self._seq_lock = Lock()

    def publish(self, message: RuntimeMessage) -> None:
        self._queue.put(message)

    def consume(self, *, timeout_s: float) -> SequencedMessage | None:
        try:
            message = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

        with self._seq_lock:
            self._runtime_seq += 1
            seq = self._runtime_seq

        return SequencedMessage(runtime_seq=seq, message=message)

    def drain(self) -> list[SequencedMessage]:
        drained: list[SequencedMessage] = []
        while True:
            item = self.consume(timeout_s=self._EMPTY)
            if item is None:
                return drained
            drained.append(item)

    def has_pending(self) -> bool:
        return not self._queue.empty()

    def pending_count(self) -> int:
        """Return an approximate pending queue depth."""

        return int(self._queue.qsize())
