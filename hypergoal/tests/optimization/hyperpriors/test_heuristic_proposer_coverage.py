"""Heuristic proposer coverage: OneOf selectors, algorithm successors, budgets."""

from __future__ import annotations

import json

import pytest

from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import ActionSurfaceIndex
from hypergoal.optimization.hyperpriors.actions.validate import (
    load_action_surface_index_payload,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.heuristic import (
    HeuristicProposalError,
    HeuristicProposer,
)
from hypergoal.optimization.sampling.trace import SamplerTrace

_CHUNK = "tier1.global"


def _categorical(
    target: str, family: str, labels: tuple[str, ...]
) -> dict[str, object]:
    return {
        "chunk_id": _CHUNK,
        "target": target,
        "target_family": family,
        "kind": "categorical",
        "n_options": len(labels),
        "option_catalog": [
            {"option_idx": idx, "label": label} for idx, label in enumerate(labels)
        ],
        "ordering": {"catalog_ordering": "test.v0", "notes": "test"},
        "bounds": {},
    }


def _surface(*, max_actions: int = 24) -> ActionSurfaceIndex:
    return load_action_surface_index_payload(
        {
            "schema_version": "hyperpriors.action_surface_index",
            "run_id": "r",
            "generation": 1,
            "created_at_utc": "2026-01-01T00:00:00Z",
            "strategy": "single_chunk",
            "chunks": [
                {
                    "chunk_id": _CHUNK,
                    "label": "Single-Chunk strategy",
                    "token_budget_hint": 0,
                    "complexity_weight": 1.0,
                }
            ],
            "targets": [
                _categorical(
                    "__ALGORITHM_GLOBAL__",
                    "algorithm_global",
                    ("Alpha", "Beta", "Gamma", "Zeta"),
                ),
                _categorical("Beta_mode", "parameter", ("a", "b")),
                _categorical("Zeta_encoder", "parameter", ("e0", "e1", "e2")),
            ],
            "budgets": {
                "max_actions": max_actions,
                "strength_levels": ["weak", "moderate", "strong"],
                "max_constraints": 0,
                "max_resample_retries": 0,
            },
        }
    )


def _evidence(idx: int, trace: SamplerTrace) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="r",
        evaluation_id=f"e{idx}",
        generation=0,
        pipeline_repr="p",
        pipeline_json={},
        pipeline_hash=f"h{idx}",
        source="base",
        sampler_trace=trace,
        status="SUCCESS",
        fitness=(0.5,),
    )


def _trace(*entries: tuple[str, str, int, str]) -> SamplerTrace:
    trace: SamplerTrace = {}
    for pos, (method, handle, value, label) in enumerate(entries):
        prefix = f"{pos:04d}"
        trace[f"{prefix}.method"] = method
        trace[f"{prefix}.handle"] = handle
        trace[f"{prefix}.value"] = value
        trace[f"{prefix}.label"] = label
    return trace


def _proposer(*, algorithms: int = 8, parameters: int = 16) -> HeuristicProposer:
    return HeuristicProposer(
        evidence_window_gens=2,
        max_algorithm_actions=algorithms,
        max_parameter_actions=parameters,
    )


def _pipeline(alg: str, encoder: int) -> SamplerTrace:
    # Trace value of weighted_choice is the per-node successor index, deliberately
    # different from the global catalog position, to pin label-based mapping.
    return _trace(
        ("weighted_choice", "STRUCT.NEXT|__START__", 7, alg),
        ("choice", "Zeta_encoder", encoder, f"Symbol(name='e{encoder}')"),
        ("weighted_choice", f"STRUCT.NEXT|{alg}", 0, "End"),
    )


def test_heuristic_prefers_oneof_choice_and_algorithm_successor() -> None:
    evidence = [
        _evidence(0, _pipeline("Zeta", 2)),
        _evidence(1, _pipeline("Zeta", 2)),
        _evidence(2, _pipeline("Beta", 1)),
    ]
    payload = _proposer().propose(
        surface_index=_surface(), evidence=evidence, run_id="r", generation=1
    )
    actions = payload["actions"]
    assert isinstance(actions, list)
    keys = [(a["target"], a["option_idx"], a["strength"]) for a in actions]
    # Zeta wins STRUCT.NEXT|__START__ 2-1 and maps to catalog index 3 (not 7);
    # End successors are not options; the OneOf head is steered by its index.
    assert keys == [
        ("__ALGORITHM_GLOBAL__", 3, "moderate"),
        ("Zeta_encoder", 2, "moderate"),
    ]


def test_heuristic_ranks_by_support_within_family_budgets() -> None:
    evidence = [
        _evidence(0, _trace(("categorical", "Beta_mode", 1, "'b'"))),
        _evidence(1, _pipeline("Zeta", 0)),
        _evidence(2, _pipeline("Zeta", 0)),
    ]
    payload = _proposer(algorithms=1, parameters=1).propose(
        surface_index=_surface(), evidence=evidence, run_id="r", generation=1
    )
    actions = payload["actions"]
    assert isinstance(actions, list)
    # Zeta_encoder (2 hits) outranks the alphabetically earlier Beta_mode (1 hit).
    assert [(a["target"], a["option_idx"]) for a in actions] == [
        ("__ALGORITHM_GLOBAL__", 3),
        ("Zeta_encoder", 0),
    ]


def test_heuristic_rejects_family_budgets_above_surface_budget() -> None:
    with pytest.raises(HeuristicProposalError, match="exceed the surface action"):
        _proposer().propose(
            surface_index=_surface(max_actions=23),
            evidence=[],
            run_id="r",
            generation=1,
        )


def test_heuristic_rejects_successor_outside_global_catalog() -> None:
    evidence = [_evidence(0, _pipeline("Omega", 0))]
    with pytest.raises(HeuristicProposalError, match="not options of"):
        _proposer().propose(
            surface_index=_surface(), evidence=evidence, run_id="r", generation=1
        )


def test_heuristic_rejects_choice_index_outside_catalog() -> None:
    evidence = [_evidence(0, _trace(("choice", "Zeta_encoder", 3, "x")))]
    with pytest.raises(HeuristicProposalError, match="outside the 3-option"):
        _proposer().propose(
            surface_index=_surface(), evidence=evidence, run_id="r", generation=1
        )


def test_heuristic_skips_tied_modes_and_end_modes() -> None:
    evidence = [
        _evidence(0, _pipeline("Zeta", 0)),
        _evidence(1, _pipeline("Beta", 1)),
    ]
    payload = _proposer().propose(
        surface_index=_surface(), evidence=evidence, run_id="r", generation=1
    )
    # STRUCT.NEXT|__START__ ties Zeta/Beta 1-1 and Zeta_encoder ties e0/e1 1-1:
    # no preference. STRUCT.NEXT|Zeta and |Beta have mode End: no action.
    assert payload["actions"] == []


def test_heuristic_collapses_algorithm_winning_several_points() -> None:
    trace = _trace(
        ("weighted_choice", "STRUCT.NEXT|__START__", 4, "Alpha"),
        ("weighted_choice", "STRUCT.NEXT|Alpha", 2, "Gamma"),
        ("weighted_choice", "STRUCT.NEXT|Gamma", 0, "End"),
    )
    other = _trace(
        ("weighted_choice", "STRUCT.NEXT|__START__", 5, "Gamma"),
        ("weighted_choice", "STRUCT.NEXT|Gamma", 0, "End"),
    )
    evidence = [_evidence(0, trace), _evidence(1, trace), _evidence(2, other)]
    payload = _proposer().propose(
        surface_index=_surface(), evidence=evidence, run_id="r", generation=1
    )
    keys = [(a["target"], a["option_idx"], a["strength"]) for a in payload["actions"]]
    # Alpha wins |__START__ 2-1; Gamma wins |Alpha 2-0 -> one action each.
    assert keys == [
        ("__ALGORITHM_GLOBAL__", 0, "moderate"),
        ("__ALGORITHM_GLOBAL__", 2, "moderate"),
    ]


def test_heuristic_ignores_failures_and_is_byte_deterministic() -> None:
    failed = PipelineEvidence(
        run_id="r",
        evaluation_id="f",
        generation=0,
        pipeline_repr="p",
        pipeline_json={},
        pipeline_hash="hf",
        source="base",
        sampler_trace=_pipeline("Omega", 0),
        status="FAILED",
        fitness=None,
    )
    evidence = [failed, _evidence(0, _pipeline("Zeta", 2))]
    first = _proposer().propose(
        surface_index=_surface(), evidence=evidence, run_id="r", generation=1
    )
    second = _proposer().propose(
        surface_index=_surface(), evidence=list(evidence), run_id="r", generation=1
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert [(a["target"], a["option_idx"]) for a in first["actions"]] == [
        ("__ALGORITHM_GLOBAL__", 3),
        ("Zeta_encoder", 2),
    ]


def test_heuristic_rejects_unlabelled_structure_entry() -> None:
    trace: SamplerTrace = {
        "0000.method": "weighted_choice",
        "0000.handle": "STRUCT.NEXT|__START__",
        "0000.value": 0,
    }
    with pytest.raises(HeuristicProposalError, match="has no label"):
        _proposer().propose(
            surface_index=_surface(),
            evidence=[_evidence(0, trace)],
            run_id="r",
            generation=1,
        )
