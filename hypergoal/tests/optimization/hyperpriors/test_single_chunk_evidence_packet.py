"""Regression tests for Tier-1 Single-Chunk evidence binding.

These tests intentionally import private helpers from the Single-Chunk LLM proposer. The evidence
packet shape is an internal contract that drives both prompt grounding and deterministic
support-counting.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.optimization.evidence.types import PipelineEvidence
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.backends.llm import (
    _build_evidence_encoding_payload,
    _build_evidence_packet,
    _build_local_observation_counts,
)
from hypergoal.optimization.sampling.trace import TraceEvent, encode_trace_events


@pytest.fixture()
def isolated_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry.registry import _ALIASES, _REGISTRY

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)


def _surface_index() -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-x",
        generation=1,
        created_at_utc="2026-03-02T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id="tier1.global",
                label="tier1",
                token_budget_hint=0,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="tier1.global",
                target="__ALGORITHM_GLOBAL__",
                target_family="algorithm_global",
                kind="categorical",
                n_options=1,
                option_catalog=(OptionCatalogEntry(option_idx=0, label="Tunable"),),
                ordering=TargetOrdering(catalog_ordering="test", notes="fixture"),
                bounds=CategoricalBounds(),
            ),
            CategoricalTarget(
                chunk_id="tier1.global",
                target="Tunable_mode",
                target_family="parameter",
                kind="categorical",
                n_options=2,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="bad"),
                    OptionCatalogEntry(option_idx=1, label="good"),
                ),
                ordering=TargetOrdering(catalog_ordering="test", notes="fixture"),
                bounds=CategoricalBounds(),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=8,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=2,
            max_resample_retries=3,
        ),
    )


def test_evidence_packet_derives_algorithm_global_decision_from_pipeline_json_without_trace() -> (
    None
):
    surface_index = _surface_index()
    evidence = PipelineEvidence(
        run_id="run-x",
        evaluation_id="eval-1",
        generation=1,
        pipeline_repr="Tunable(mode=good)",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Tunable",
                    "module": "test",
                    "params": {"mode": "good"},
                }
            ]
        },
        pipeline_hash="hash-1",
        source="base",
        sampler_trace={},
        status="SUCCESS",
        fitness=(0.5,),
        evaluation_seq=0,
    )

    packet = _build_evidence_packet(
        evidence=[evidence],
        evidence_window_gens=1,
        surface_index=surface_index,
    )
    items = packet.get("items")
    assert isinstance(items, tuple)
    assert len(items) == 1
    item = items[0]
    # Post-fix expectation: algorithm evidence becomes visible to deterministic support counters.
    assert "__ALGORITHM_GLOBAL__=0" in item.decisions


def test_evidence_encoding_payload_includes_algorithm_only_binds() -> None:
    surface_index = _surface_index()
    trace = encode_trace_events(
        [
            TraceEvent(
                method="categorical",
                handle="Tunable_mode",
                value=1,
                label="good",
            )
        ]
    )
    evidence = PipelineEvidence(
        run_id="run-x",
        evaluation_id="eval-2",
        generation=1,
        pipeline_repr="Tunable(mode=good)",
        pipeline_json={
            "algorithms": [
                {
                    "name": "Tunable",
                    "module": "test",
                    "params": {"mode": "good"},
                }
            ]
        },
        pipeline_hash="hash-2",
        source="base",
        sampler_trace=trace,
        status="SUCCESS",
        fitness=(0.5,),
        evaluation_seq=0,
    )
    packet = _build_evidence_packet(
        evidence=[evidence],
        evidence_window_gens=1,
        surface_index=surface_index,
    )
    payload = _build_evidence_encoding_payload(packet)
    assert payload["schema_version"] == "hyperpriors.evidence_packet.v1"
    assert payload["n_items"] == 1
    item = payload["items"][0]
    binds = item["binds"]
    assert "ALG|Tunable" in binds
    assert all(not str(bind).startswith("TGT|") for bind in binds)


def test_single_chunk_local_observation_counts_include_nested_base_model(
    isolated_registry,
) -> None:
    from hypergoal.core.registry import register_algorithm

    @register_algorithm(tags=["wrapped-base"])
    class WrappedBaseModelA(AlgorithmBase):
        def run(self, X: object) -> object:
            return X

    surface_index = ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="run-x",
        generation=1,
        created_at_utc="2026-04-23T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id="tier1.global",
                label="tier1",
                token_budget_hint=0,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="tier1.global",
                target="__ALGORITHM_GLOBAL__",
                target_family="algorithm_global",
                kind="categorical",
                n_options=1,
                option_catalog=(
                    OptionCatalogEntry(option_idx=0, label="WrappedBaseModelA"),
                ),
                ordering=TargetOrdering(catalog_ordering="test", notes="fixture"),
                bounds=CategoricalBounds(),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=8,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=2,
            max_resample_retries=3,
        ),
    )
    surface_payload = {
        "targets": [
            {
                "target": "__ALGORITHM_GLOBAL__",
                "target_family": "algorithm_global",
                "kind": "categorical",
                "n_options": 1,
                "option_catalog": [
                    {"option_idx": 0, "label": "WrappedBaseModelA"},
                ],
            }
        ]
    }
    evidence = PipelineEvidence(
        run_id="run-x",
        evaluation_id="eval-nested",
        generation=1,
        pipeline_repr="WrappedClassifier(base_model=...)",
        pipeline_json={
            "algorithms": [
                {
                    "name": "WrappedClassifier",
                    "module": "test",
                    "params": {
                        "base_model": {
                            "algorithm": "test.WrappedBaseModelA",
                            "params": {},
                        }
                    },
                }
            ]
        },
        pipeline_hash="hash-nested",
        source="base",
        sampler_trace={},
        status="SUCCESS",
        fitness=(0.5,),
        evaluation_seq=0,
    )

    counts = _build_local_observation_counts(
        surface_index=surface_index,
        surface_index_payload=surface_payload,
        evidence_window=[evidence],
    )

    assert counts["WrappedBaseModelA"] == 1
