"""Runtime message envelopes for interactive search observability."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4
from typing import Literal

from hypergoal.observability.events import JsonValue, RunEvent, utc_now_iso


@dataclass(frozen=True, slots=True)
class RunEventMessage:
    """Message carrying a versioned search run event."""

    event: RunEvent


@dataclass(frozen=True, slots=True)
class CommandMessage:
    """Raw command captured from terminal input."""

    raw_command: str
    command_id: str = field(default_factory=lambda: uuid4().hex)
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True, slots=True)
class CommandExecutionMessage:
    """Typed command execution result ready for reducer application."""

    raw_command: str
    command_id: str
    phase: Literal["accepted", "result"]
    timestamp: str
    status: Literal["ok", "error"]
    action: str
    message: str
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SystemMessage:
    """Runtime control message produced by system components."""

    kind: Literal[
        "shutdown",
        "set_population_size",
        "pipeline_sampled",
        "search_space_graph",
        "model_update_batch",
        "stop_request",
    ]
    timestamp: str = field(default_factory=utc_now_iso)
    payload: dict[str, JsonValue] = field(default_factory=dict)


RuntimeMessage = (
    RunEventMessage | CommandMessage | CommandExecutionMessage | SystemMessage
)


@dataclass(frozen=True, slots=True)
class SequencedMessage:
    """Message envelope with consumer-assigned monotonic runtime sequence."""

    runtime_seq: int
    message: RuntimeMessage
