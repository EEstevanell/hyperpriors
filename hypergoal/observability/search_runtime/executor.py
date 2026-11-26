"""Command-action executor to runtime messages."""

from __future__ import annotations

from hypergoal.observability.search_runtime.messages import CommandExecutionMessage
from hypergoal.observability.search_runtime.parser import CommandAction


def execute_command(
    *,
    raw_command: str,
    command_id: str,
    timestamp: str,
    action: CommandAction,
) -> CommandExecutionMessage:
    """Convert parsed action into a reducer-ready command-execution message."""

    return CommandExecutionMessage(
        raw_command=raw_command,
        command_id=command_id,
        phase="result",
        timestamp=timestamp,
        status="ok" if action.ok else "error",
        action=action.kind,
        message=action.message,
        metadata={k: v for k, v in action.metadata.items()},
    )
