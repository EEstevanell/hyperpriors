"""No-op proposer for Single-Chunk strategy."""

from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import ActionSurfaceIndex

_ENVELOPE_SCHEMA_VERSION = "hyperpriors.action_envelope.tier1"


class NoopProposer:
    """Returns an empty ActionEnvelope with no actions or constraints."""

    def propose(
        self,
        *,
        surface_index: ActionSurfaceIndex,
        run_id: str,
        generation: int,
    ) -> dict[str, object]:
        _ = surface_index
        return {
            "schema_version": _ENVELOPE_SCHEMA_VERSION,
            "run_id": run_id,
            "generation": generation,
            "actions": [],
            "constraints": [],
            "notes": "noop proposer: no actions proposed",
        }
