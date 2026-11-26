from __future__ import annotations

from hypergoal.observability.events import RunEvent
from hypergoal.observability.search_runtime.bus import RuntimeBus
from hypergoal.observability.search_runtime.messages import RunEventMessage


def test_runtime_bus_assigns_monotonic_runtime_seq() -> None:
    bus = RuntimeBus()
    bus.publish(
        RunEventMessage(
            event=RunEvent(
                event_type="run_start",
                run_id="run",
                timestamp="2026-01-01T00:00:00+00:00",
            )
        )
    )
    bus.publish(
        RunEventMessage(
            event=RunEvent(
                event_type="run_end",
                run_id="run",
                timestamp="2026-01-01T00:00:01+00:00",
            )
        )
    )

    first = bus.consume(timeout_s=0.1)
    second = bus.consume(timeout_s=0.1)

    assert first is not None
    assert second is not None
    assert first.runtime_seq == 1
    assert second.runtime_seq == 2
