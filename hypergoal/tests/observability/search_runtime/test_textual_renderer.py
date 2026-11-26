from __future__ import annotations

from threading import Event

from hypergoal.observability.renderers.interactive.textual_renderer import (
    InteractiveTextualRenderer,
)
from hypergoal.observability.renderers.base import RunViewState


class _FakeApp:
    def __init__(self) -> None:
        self._entered = Event()
        self.exit_calls = 0
        self.run_calls = 0
        self.calls: list[str] = []

    def run(self) -> None:
        self.run_calls += 1
        self._entered.set()

    def call_from_thread(self, fn, *args) -> None:  # noqa: ANN001
        fn(*args)

    def set_command_publisher(self, publisher) -> None:  # noqa: ANN001
        _ = publisher

    def update_state(self, state) -> None:  # noqa: ANN001
        _ = state
        self.calls.append("update_state")

    def exit(self) -> None:
        self.exit_calls += 1
        self.calls.append("exit")


class _Event:
    def __init__(self, event_type: str) -> None:
        self.event_type = event_type


def test_textual_renderer_runs_loop_in_current_thread(monkeypatch) -> None:
    app = _FakeApp()
    monkeypatch.setattr(
        InteractiveTextualRenderer,
        "_build_app",
        lambda self: app,
    )

    renderer = InteractiveTextualRenderer()
    renderer.run_interactive_loop()
    assert app.run_calls == 1


def test_textual_renderer_close_is_idempotent(monkeypatch) -> None:
    app = _FakeApp()
    monkeypatch.setattr(
        InteractiveTextualRenderer,
        "_build_app",
        lambda self: app,
    )

    renderer = InteractiveTextualRenderer()
    state = RunViewState(run_id="run", mode="interactive")
    renderer.close(state)
    renderer.close(state)
    assert app.exit_calls == 1


def test_textual_renderer_updates_state_before_exit_on_run_end(monkeypatch) -> None:
    app = _FakeApp()
    monkeypatch.setattr(
        InteractiveTextualRenderer,
        "_build_app",
        lambda self: app,
    )

    renderer = InteractiveTextualRenderer()
    state = RunViewState(run_id="run", mode="interactive")
    renderer.on_event(_Event("run_end"), state)
    assert app.calls == ["update_state", "exit"]
