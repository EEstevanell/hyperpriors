"""Textual interactive renderer for search progress."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Callable

from hypergoal.observability.events import RunEvent
from hypergoal.observability.renderers.base import RunViewState

CommandPublisher = Callable[[str], None]


@dataclass(slots=True)
class InteractiveTextualRenderer:
    """Render-only Textual backend with event-driven command ingress."""

    _ready_event: Event = field(default_factory=Event, init=False)
    _app: object | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)
    _command_publisher: CommandPublisher | None = field(default=None, init=False)
    _command_lock: Lock = field(default_factory=Lock, init=False)

    def __post_init__(self) -> None:
        self._app = self._build_app()

    def attach_command_publisher(self, publisher: CommandPublisher) -> None:
        """Bind runtime command publisher used by UI input events."""

        with self._command_lock:
            self._command_publisher = publisher

        app = self._app
        if app is None:
            return
        try:
            app.call_from_thread(app.set_command_publisher, publisher)
        except BaseException:
            app.set_command_publisher(publisher)

    def on_event(self, event: RunEvent, state: RunViewState) -> None:
        self.on_state(state)
        if event.event_type == "run_end":
            self._request_exit()

    def on_state(self, state: RunViewState) -> None:
        app = self._app
        if app is None or self._closed:
            return
        try:
            app.call_from_thread(app.update_state, state)
        except BaseException:
            app.update_state(state)

    def close(self, state: RunViewState) -> None:
        if self._closed:
            return
        app = self._app
        if app is not None:
            try:
                app.call_from_thread(app.update_state, state)
            except BaseException:
                pass
            self._request_exit()
        self._closed = True
        self._app = None

    def _build_app(self) -> object:
        try:
            from hypergoal.observability.renderers.interactive.textual_app import (
                TextualRuntimeApp,
            )
        except Exception as exc:  # pragma: no cover - import dependency boundary
            raise RuntimeError(
                "Textual interactive renderer requires `textual` runtime dependency."
            ) from exc

        return TextualRuntimeApp(
            initial_state=RunViewState(run_id="pending", mode="interactive"),
            ready_event=self._ready_event,
            command_publisher=self._publish_from_ui,
        )

    def _publish_from_ui(self, command: str) -> None:
        with self._command_lock:
            publisher = self._command_publisher
        if publisher is not None:
            publisher(command)

    def run_interactive_loop(self) -> None:
        """Run Textual UI loop in the current thread.

        Textual signal handling requires the app to run on the main thread.
        """

        if self._closed:
            return
        app = self._app
        if app is None:
            return
        app.run()
        self._closed = True

    def _request_exit(self) -> None:
        app = self._app
        if app is not None:
            try:
                app.call_from_thread(app.exit)
            except BaseException:
                try:
                    app.exit()
                except BaseException:
                    pass
