"""Typed contracts for API search workflow orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import hypergoal.api.runtime.stop_conditions as runtime_stop_conditions

if TYPE_CHECKING:
    from hypergoal.optimization.search import SearchResult


@dataclass(frozen=True, slots=True)
class TerminalOutcome:
    """Canonical terminal outcome used across events and summary artifacts."""

    success: bool
    termination_reason: runtime_stop_conditions.SearchTerminationReason
    error_message: str | None


@dataclass(frozen=True, slots=True)
class SearchExecutionOutcome:
    """Execution outcome required to build final `SearchRun` contract."""

    run_id: str
    run_root: Path
    evidence_root: Path
    artifacts_root: Path
    results: list[SearchResult]
    search_space_metadata_path: Path
    run_config_metadata: dict[str, object]
    run_config_metadata_path: Path
    search_summary_path: Path
    terminal: TerminalOutcome
