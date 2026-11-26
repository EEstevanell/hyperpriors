"""JSONL renderer for machine-readable event streams."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sys
from typing import TextIO

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState


@dataclass(slots=True)
class JsonlRenderer:
    """Emit one JSON object per event to a text stream."""

    stream: TextIO = field(default_factory=lambda: sys.stdout)

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        _ = state
        payload = event.to_dict()
        self.stream.write(json.dumps(payload, sort_keys=True) + "\n")
        self.stream.flush()

    def on_state(self, state: RunViewState) -> None:
        _ = state

    def close(self, state: RunViewState) -> None:
        _ = state
        self.stream.flush()
