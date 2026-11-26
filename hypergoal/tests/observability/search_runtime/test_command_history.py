from __future__ import annotations

from hypergoal.observability.renderers.interactive.command_history import (
    CommandHistory,
)


def test_command_history_deduplicates_adjacent_commands() -> None:
    history = CommandHistory()
    history.record("help")
    history.record("help")
    history.record("stop")
    assert history.previous("") == "stop"
    assert history.previous("") == "help"


def test_command_history_navigation_roundtrip_restores_pending_input() -> None:
    history = CommandHistory()
    history.record("help")
    history.record("inspect 1")

    assert history.previous("mo") == "inspect 1"
    assert history.previous("") == "help"
    assert history.next("") == "inspect 1"
    assert history.next("") == "mo"
