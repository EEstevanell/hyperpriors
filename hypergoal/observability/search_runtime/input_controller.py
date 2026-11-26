"""Independent terminal input controller for interactive search mode."""

from __future__ import annotations

import io
import select
import threading
from typing import TextIO

from hypergoal.observability.search_runtime.bus import RuntimeBus
from hypergoal.observability.search_runtime.messages import CommandMessage


class InputController:
    """Read commands from terminal input and publish them to the runtime bus."""

    def __init__(
        self,
        *,
        bus: RuntimeBus,
        stream: TextIO,
        poll_interval_s: float = 0.1,
    ) -> None:
        self._bus = bus
        self._stream = stream
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="hypergoal-search-input",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, join_timeout_s: float) -> bool:
        self._stop_event.set()
        if self._thread is None:
            return True
        self._thread.join(timeout=max(0.01, float(join_timeout_s)))
        return not self._thread.is_alive()

    def _run(self) -> None:
        if not hasattr(self._stream, "fileno"):
            return

        try:
            fd = self._stream.fileno()
        except (io.UnsupportedOperation, ValueError):
            return

        while not self._stop_event.is_set():
            try:
                readable, _, _ = select.select([fd], [], [], self._poll_interval_s)
            except (OSError, ValueError):
                return

            if not readable:
                continue

            raw = self._stream.readline()
            if raw == "":
                return

            command = raw.strip()
            if not command:
                continue

            self._bus.publish(CommandMessage(raw_command=command))
