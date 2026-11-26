"""In-memory command history for interactive UI input navigation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class CommandHistory:
    """Track submitted commands and provide up/down navigation semantics."""

    _entries: list[str] = field(default_factory=list)
    _index: int = -1
    _pending_input: str = ""

    def record(self, command: str) -> None:
        normalized = command.strip()
        if not normalized:
            return
        if self._entries and self._entries[-1] == normalized:
            self.reset_navigation()
            return
        self._entries.append(normalized)
        self.reset_navigation()

    def previous(self, current_input: str) -> str:
        if not self._entries:
            return current_input

        if self._index == -1:
            self._pending_input = current_input
            self._index = len(self._entries) - 1
            return self._entries[self._index]

        if self._index <= 0:
            self._index = 0
            return self._entries[self._index]

        self._index -= 1
        return self._entries[self._index]

    def next(self, current_input: str) -> str:
        _ = current_input
        if not self._entries:
            return ""

        if self._index == -1:
            return self._pending_input

        if self._index >= len(self._entries) - 1:
            self._index = -1
            return self._pending_input

        self._index += 1
        return self._entries[self._index]

    def reset_navigation(self) -> None:
        self._index = -1
        self._pending_input = ""
