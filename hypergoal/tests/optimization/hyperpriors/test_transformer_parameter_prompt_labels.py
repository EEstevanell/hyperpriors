from __future__ import annotations

from hypergoal.optimization.hyperpriors.actions.types import (
    ActionSurfaceBudgets,
    ActionSurfaceIndex,
    CategoricalBounds,
    CategoricalTarget,
    OptionCatalogEntry,
    TargetOrdering,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.algorithm_text import (
    _render_stage2_categorical_preview_item,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.parameter_text import (
    render_parameter_target_inventory_text,
)


def _categorical_target(name: str, labels: tuple[str, ...]) -> CategoricalTarget:
    return CategoricalTarget(
        chunk_id="chunk",
        target=name,
        target_family="parameter",
        kind="categorical",
        n_options=len(labels),
        option_catalog=tuple(
            OptionCatalogEntry(option_idx=index, label=label)
            for index, label in enumerate(labels)
        ),
        ordering=TargetOrdering(catalog_ordering="option_idx", notes="test"),
        bounds=CategoricalBounds(),
    )


def _surface(*targets: CategoricalTarget) -> ActionSurfaceIndex:
    return ActionSurfaceIndex(
        schema_version="hyperpriors.action_surface_index",
        run_id="parameter-label-test",
        generation=1,
        created_at_utc="2026-04-29T00:00:00Z",
        strategy="hierarchical",
        chunks=(),
        targets=targets,
        budgets=ActionSurfaceBudgets(
            max_actions=4,
            strength_levels=("weak", "moderate", "strong"),
            max_constraints=0,
            max_resample_retries=0,
        ),
    )


def test_stage2_transformer_base_model_preview_renders_exact_integer_labels() -> None:
    input_target = _categorical_target(
        "WrappedBaseModelA_input_length_level",
        ("64", "128", "256"),
    )
    batch_target = _categorical_target(
        "WrappedBaseModelA_train_batch_size_level",
        ("2", "4", "8"),
    )

    input_preview = _render_stage2_categorical_preview_item(
        local_name="input_length_level",
        target=input_target,
    )
    batch_preview = _render_stage2_categorical_preview_item(
        local_name="train_batch_size_level",
        target=batch_target,
    )

    assert input_preview == "input_length_level [64, 128, 256]"
    assert batch_preview == "train_batch_size_level [2, 4, 8]"
    assert "input tokens" not in input_preview
    assert "examples per microbatch" not in batch_preview
    assert "12.5%" not in input_preview
    assert "xs" not in batch_preview


def test_stage3_transformer_base_model_inventory_renders_exact_integer_labels() -> None:
    text = render_parameter_target_inventory_text(
        surface=_surface(
            _categorical_target(
                "WrappedBaseModelA_input_length_level",
                ("64", "128", "256"),
            ),
            _categorical_target(
                "WrappedBaseModelA_output_length_level",
                ("16", "32", "64"),
            ),
            _categorical_target(
                "WrappedBaseModelA_train_batch_size_level",
                ("2", "4", "8"),
            ),
        )
    )

    assert "WrappedBaseModelA_input_length_level options=[64, 128, 256]" in text
    assert "WrappedBaseModelA_output_length_level options=[16, 32, 64]" in text
    assert "WrappedBaseModelA_train_batch_size_level options=[2, 4, 8]" in text
    assert "input tokens" not in text
    assert "output tokens" not in text
    assert "examples per microbatch" not in text
    assert "75%" not in text
    assert "xs" not in text
