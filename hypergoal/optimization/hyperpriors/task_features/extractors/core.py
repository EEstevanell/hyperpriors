"""Core extractor for baseline task-context fields used in prompts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from hypergoal.core.typesystem.base import SemanticType, Target
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError
from hypergoal.optimization.hyperpriors.task_features.types import (
    TaskFeatureInput,
    TaskFeatureMap,
    normalize_task_feature_value,
)


class CoreTaskFeatureExtractor:
    """Always-on extractor for baseline task-context metadata."""

    def name(self) -> str:
        return "core"

    def supports(self, *, input: TaskFeatureInput) -> bool:
        _ = input
        return True

    def extract(self, *, input: TaskFeatureInput) -> TaskFeatureMap:
        input_type_names, output_type_name, has_target = extract_semantic_type_names(
            state=input.state
        )
        objective_names, objective_directions = extract_objective_metadata(
            state=input.state
        )
        return {
            "problem_family": infer_problem_family(
                output_type_name=output_type_name,
                objective_names=objective_names,
                has_target=has_target,
            ),
            "input_type_names": input_type_names,
            "output_type_name": output_type_name,
            "objective_names": objective_names,
            "objective_directions": objective_directions,
            "dataset_num_rows": resolve_dataset_num_rows(state=input.state),
            "dataset_description": normalize_task_feature_value(
                input.dataset_description
            ),
        }


def extract_semantic_type_names(*, state: "SearchState") -> tuple[str, str, bool]:
    fields = _state_schema_fields(state=state)
    input_names: list[str] = []
    output_name = "unknown"
    has_target = False
    for field_name, field_spec in fields.items():
        semantic_type = field_spec.semantic_type
        if field_name == "target":
            has_target = True
            output_name = display_semantic_type_name(
                unwrap_target_semantic_type(semantic_type)
            )
            continue
        input_names.append(display_semantic_type_name(semantic_type))
    return (
        ", ".join(input_names) if len(input_names) > 0 else "unknown",
        output_name,
        has_target,
    )


def extract_objective_metadata(*, state: "SearchState") -> tuple[str, str]:
    objective_names = ", ".join(spec.name for spec in state.objectives)
    directions: list[str] = []
    for idx, _spec in enumerate(state.objectives):
        if idx < len(state.maximize):
            directions.append("maximize" if state.maximize[idx] else "minimize")
        else:
            directions.append("unknown")
    return (
        objective_names if objective_names else "unknown",
        ", ".join(directions) if len(directions) > 0 else "unknown",
    )


def display_semantic_type_name(semantic_type: type[object]) -> str:
    if isinstance(semantic_type, type) and issubclass(semantic_type, SemanticType):
        return repr(semantic_type)
    if isinstance(semantic_type, type):
        return semantic_type.__name__
    return str(semantic_type)


def unwrap_target_semantic_type(semantic_type: type[object]) -> type[object]:
    if not isinstance(semantic_type, type):
        return semantic_type
    if not issubclass(semantic_type, Target):
        return semantic_type
    getter = getattr(semantic_type, "_get_internal_type", None)
    if callable(getter):
        try:
            resolved = getter()
        except TypeError:  # pragma: no cover - defensive guard
            return semantic_type
        if isinstance(resolved, type):
            return resolved
    internal = getattr(semantic_type, "__internal_type__", None)
    if isinstance(internal, type):
        return internal
    return semantic_type


def infer_problem_family(
    *, output_type_name: str, objective_names: str, has_target: bool
) -> str:
    if not has_target:
        return "unsupervised"
    if output_type_name == "unknown":
        return "unknown"
    key = f"{output_type_name} {objective_names}".lower()
    if any(token in key for token in ("label", "class", "sentiment", "boolean")):
        return "classification"
    if any(token in key for token in ("regression", "continuous", "number", "float")):
        return "regression"
    if any(token in key for token in ("generatedtext", "text", "document", "token")):
        return "generative"
    return "classification"


def resolve_dataset_num_rows(*, state: "SearchState") -> str:
    data_ref = state.data_ref
    value = getattr(data_ref, "num_rows", None)
    if isinstance(value, int) and value >= 0:
        return str(value)
    return "unknown"


def _state_schema_fields(*, state: "SearchState") -> Mapping[str, object]:
    schema = getattr(state.data_ref, "schema", None)
    if schema is None:
        raise HyperpriorsConfigError(
            "SearchState.data_ref is missing schema required for task feature extraction.",
            details={"extractor": "core"},
        )
    fields = getattr(schema, "fields", None)
    if not isinstance(fields, Mapping):
        raise HyperpriorsConfigError(
            "SearchState.data_ref.schema.fields must be a mapping.",
            details={"extractor": "core"},
        )
    return fields


if TYPE_CHECKING:
    from hypergoal.optimization.search.state import SearchState
