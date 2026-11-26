from __future__ import annotations

import os
from pathlib import Path

from hypergoal.observability.search_runtime.bus import RuntimeBus
from hypergoal.observability.search_runtime.input_controller import InputController
from hypergoal.observability.search_runtime.messages import CommandMessage


def test_input_controller_publishes_commands_from_stream(tmp_path: Path) -> None:
    _ = tmp_path
    bus = RuntimeBus()

    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "r", encoding="utf-8") as stream:
            controller = InputController(bus=bus, stream=stream, poll_interval_s=0.01)
            controller.start()
            os.write(write_fd, b"help\n")

            message = bus.consume(timeout_s=1.0)
            assert message is not None
            assert isinstance(message.message, CommandMessage)
            assert message.message.raw_command == "help"

            assert controller.stop(join_timeout_s=1.0) is True
    finally:
        os.close(write_fd)
