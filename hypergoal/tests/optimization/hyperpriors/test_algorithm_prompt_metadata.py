from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.registry import get_algorithm, register_algorithm
from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    CategoricalBounds,
    CategoricalTarget,
    ChunkSpec,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.context.algorithm_prompt_metadata import (
    build_algorithm_prompt_metadata,
    render_algorithm_prompt_metadata_lines,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.algorithm_text import (
    render_algorithm_cards_text as render_hierarchical_algorithm_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.context.prompt_state import (
    render_algorithm_local_cards_text,
)
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.types import MatrixContinuousDense, VectorContinuous


@register_algorithm(tags=["test"])
class PromptMetadataAlgorithm(AlgorithmBase):
    family = "decoder-generation"
    parameter_count = 1_260_000_000
    context_window = 32768
    resource_modes_supported = ["fp32", "bf16", "fp16", "int8", "int4"]

    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


@register_algorithm(tags=["test"])
class PromptNoMetadataAlgorithm(AlgorithmBase):
    def run(self, X: MatrixContinuousDense) -> VectorContinuous:
        _ = X
        return [0.0]


def _ensure_prompt_metadata_algorithms_registered() -> None:
    if get_algorithm("PromptMetadataAlgorithm") is None:
        register_algorithm(tags=["test"])(PromptMetadataAlgorithm)
    if get_algorithm("PromptNoMetadataAlgorithm") is None:
        register_algorithm(tags=["test"])(PromptNoMetadataAlgorithm)


def test_build_algorithm_prompt_metadata_uses_registry_attrs_only() -> None:
    _ensure_prompt_metadata_algorithms_registered()

    metadata = build_algorithm_prompt_metadata("PromptMetadataAlgorithm")

    assert metadata is not None
    assert metadata.family == "decoder-generation"
    assert metadata.parameter_count == 1_260_000_000
    assert metadata.context_window == 32768
    assert metadata.resource_modes_supported == (
        "fp32",
        "bf16",
        "fp16",
        "int8",
        "int4",
    )


def test_render_algorithm_prompt_metadata_lines_omits_missing_metadata() -> None:
    _ensure_prompt_metadata_algorithms_registered()

    assert render_algorithm_prompt_metadata_lines("PromptNoMetadataAlgorithm") == []
    assert render_algorithm_prompt_metadata_lines("DefinitelyMissingAlgorithm") == []


def test_render_algorithm_prompt_metadata_lines_compacts_parameter_count() -> None:
    _ensure_prompt_metadata_algorithms_registered()

    lines = render_algorithm_prompt_metadata_lines("PromptMetadataAlgorithm")

    assert lines == [
        "- family: decoder-generation",
        "- params: 1.3B",
        "- context: 32768",
    ]


def test_single_chunk_algorithm_cards_render_model_profile_only_when_available() -> (
    None
):
    _ensure_prompt_metadata_algorithms_registered()

    rendered = render_algorithm_local_cards_text(
        surface=_single_chunk_surface(
            "PromptMetadataAlgorithm",
            "PromptNoMetadataAlgorithm",
        ),
        base_model=ProbabilityModel(),
        evidence_window=(),
        prior_realized_effects_text="No prior realized effects.",
    )

    assert "=== Algorithm: PromptMetadataAlgorithm ===" in rendered
    assert "Model profile:" in rendered
    assert "- params: 1.3B" in rendered
    assert "=== Algorithm: PromptNoMetadataAlgorithm ===" in rendered
    no_metadata_block = rendered.split(
        "=== Algorithm: PromptNoMetadataAlgorithm ===", maxsplit=1
    )[1]
    assert "Model profile:" not in no_metadata_block
    assert "None" not in rendered


def test_hierarchical_algorithm_cards_render_model_profile_only_when_available() -> (
    None
):
    _ensure_prompt_metadata_algorithms_registered()

    rendered = render_hierarchical_algorithm_cards_text(
        surface={
            "algorithms": [
                {"algorithm_id": "PromptMetadataAlgorithm"},
                {"algorithm_id": "PromptNoMetadataAlgorithm"},
            ]
        },
        parameter_surface=_empty_parameter_surface(),
        algorithm_evidence=(
            {"algorithm_id": "PromptMetadataAlgorithm", "evaluations": 0},
            {"algorithm_id": "PromptNoMetadataAlgorithm", "evaluations": 0},
        ),
        evaluation_counts={},
    )

    assert "=== Algorithm: PromptMetadataAlgorithm ===" in rendered
    assert "Model profile:" in rendered
    assert "- params: 1.3B" in rendered
    no_metadata_block = rendered.split(
        "=== Algorithm: PromptNoMetadataAlgorithm ===", maxsplit=1
    )[1]
    assert "Model profile:" not in no_metadata_block
    assert "None" not in rendered


def _single_chunk_surface(*algorithm_names: str) -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="v1",
        run_id="test-run",
        generation=0,
        created_at_utc="2026-04-08T00:00:00Z",
        strategy="single_chunk",
        chunks=(
            ChunkSpec(
                chunk_id="algorithms",
                label="Algorithms",
                token_budget_hint=128,
                complexity_weight=1.0,
            ),
        ),
        targets=(
            CategoricalTarget(
                chunk_id="algorithms",
                target="__ALGORITHM_GLOBAL__",
                target_family="algorithm_global",
                kind="categorical",
                n_options=len(algorithm_names),
                option_catalog=tuple(
                    OptionCatalogEntry(option_idx=index, label=name)
                    for index, name in enumerate(algorithm_names)
                ),
                ordering=TargetOrdering(
                    catalog_ordering="fixed",
                    notes="test",
                ),
                bounds=CategoricalBounds(),
            ),
        ),
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def _empty_parameter_surface() -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="v1",
        run_id="test-run",
        generation=0,
        created_at_utc="2026-04-08T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=(),
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )
