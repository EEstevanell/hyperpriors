"""Placement and gate state of nested components in recorded hierarchical pipelines.

A nested component is an algorithm sampled as a constructor parameter of another
algorithm (its host) through a selector. A selector declared with
``select_algorithm(..., active_when="<flag>")`` is gated: the host uses the selected
component only when that boolean flag is true. The grammar still samples the component
when the flag is false, so the recorded pipeline names it although it never ran.

This module is the single source of truth for that state in the hierarchical strategy:
evidence projection uses it to withhold credit from components that did not run, and the
trace renderer uses it to show where a nested component sits and whether it was active.
Gate values are read from the recorded ``pipeline_json``, so stored runs are supported.
Hosts that are not registered are treated as ungated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from hypergoal.core.grammar import selector_gates
from hypergoal.core.registry import get_algorithm
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalHyperpriorError,
)

_NO_GATES: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class NestedComponentPlacement:
    """One nested component slot inside a recorded pipeline.

    ``host_id`` is the immediate host (the step or nested component whose parameter
    holds the slot) and ``host_step_index`` the top-level step that contains it.
    ``gate_open`` is true when the slot is ungated or its own gate is true; ``active``
    additionally requires every enclosing gate to be open.
    """

    component_id: str
    component_params: Mapping[str, object]
    host_id: str
    host_step_index: int
    selector: str
    gate: str | None
    gate_open: bool
    active: bool


@dataclass(frozen=True, slots=True)
class NestedActivity:
    """Nested components and selector handles that did not run in one pipeline.

    A component is inactive when every placement of it is inactive and it is not also a
    top-level step. A selector handle (``"{host}_{selector}"``) is inactive when every
    placement through it is gated off.
    """

    inactive_component_ids: frozenset[str]
    inactive_selector_handles: frozenset[str]


NO_NESTED_ACTIVITY = NestedActivity(
    inactive_component_ids=frozenset(),
    inactive_selector_handles=frozenset(),
)


def component_payload(value: object) -> tuple[str, Mapping[str, object]] | None:
    """Return ``(name, params)`` of a recorded ``{"algorithm", "params"}`` payload."""

    if not isinstance(value, Mapping):
        return None
    algorithm = value.get("algorithm")
    params = value.get("params")
    if not isinstance(algorithm, str) or not isinstance(params, Mapping):
        return None
    return algorithm.rsplit(".", maxsplit=1)[-1], params


def declared_selector_gates(algorithm_id: str) -> Mapping[str, str]:
    """Return ``{selector: gate}`` declared by a registered algorithm, else no gates."""

    cls = get_algorithm(algorithm_id)
    return _NO_GATES if cls is None else selector_gates(cls)


def selector_gate_state(
    *,
    host_id: str,
    params: Mapping[str, object],
    selector: str,
) -> tuple[str | None, bool]:
    """Return the gate guarding ``host_id.selector`` and whether it is open."""

    gate = declared_selector_gates(host_id).get(selector)
    if gate is None:
        return None, True
    value = params.get(gate)
    if not isinstance(value, bool):
        raise HierarchicalHyperpriorError(
            f"Recorded {host_id} parameters carry no boolean value for gate {gate!r} "
            f"of selector {selector!r}.",
            details={
                "host": host_id,
                "selector": selector,
                "gate": gate,
                "value": value,
            },
        )
    return gate, value


def recorded_pipeline_steps(
    pipeline_json: object,
) -> tuple[Mapping[str, object], ...]:
    """Return the recorded top-level steps of a pipeline, in order."""

    if not isinstance(pipeline_json, Mapping):
        return ()
    algorithms = pipeline_json.get("algorithms")
    if not isinstance(algorithms, list):
        return ()
    return tuple(step for step in algorithms if isinstance(step, Mapping))


def nested_component_placements(
    pipeline_json: object,
) -> tuple[NestedComponentPlacement, ...]:
    """Return every nested component slot of a recorded pipeline, in walk order."""

    placements: list[NestedComponentPlacement] = []
    for step_index, step in enumerate(recorded_pipeline_steps(pipeline_json)):
        name = step.get("name")
        params = step.get("params")
        if not isinstance(name, str) or not isinstance(params, Mapping):
            continue
        _collect_placements(
            host_id=name.rsplit(".", maxsplit=1)[-1],
            params=params,
            step_index=step_index,
            enclosing_active=True,
            placements=placements,
        )
    return tuple(placements)


def nested_activity(pipeline_json: object) -> NestedActivity:
    """Return the nested components and selector handles that did not run."""

    placements = nested_component_placements(pipeline_json)
    if not placements:
        return NO_NESTED_ACTIVITY
    top_level_ids = {
        name.rsplit(".", maxsplit=1)[-1]
        for step in recorded_pipeline_steps(pipeline_json)
        if isinstance(name := step.get("name"), str)
    }
    active_components = {p.component_id for p in placements if p.active}
    open_handles = {f"{p.host_id}_{p.selector}" for p in placements if p.gate_open}
    return NestedActivity(
        inactive_component_ids=frozenset(
            p.component_id
            for p in placements
            if p.component_id not in active_components
            and p.component_id not in top_level_ids
        ),
        inactive_selector_handles=frozenset(
            handle
            for p in placements
            if (handle := f"{p.host_id}_{p.selector}") not in open_handles
        ),
    )


def _collect_placements(
    *,
    host_id: str,
    params: Mapping[str, object],
    step_index: int,
    enclosing_active: bool,
    placements: list[NestedComponentPlacement],
) -> None:
    for selector in sorted(params):
        payload = component_payload(params[selector])
        if payload is None:
            continue
        component_id, component_params = payload
        gate, gate_open = selector_gate_state(
            host_id=host_id,
            params=params,
            selector=selector,
        )
        active = enclosing_active and gate_open
        placements.append(
            NestedComponentPlacement(
                component_id=component_id,
                component_params=component_params,
                host_id=host_id,
                host_step_index=step_index,
                selector=selector,
                gate=gate,
                gate_open=gate_open,
                active=active,
            )
        )
        _collect_placements(
            host_id=component_id,
            params=component_params,
            step_index=step_index,
            enclosing_active=active,
            placements=placements,
        )
