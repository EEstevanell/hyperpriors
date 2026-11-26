"""Semantic-type signature resolution for the hierarchical strategy."""

from __future__ import annotations

import re
from typing import cast

from hypergoal.core.typesystem.base import (
    SemanticRef,
    SemanticType,
    _resolve_semantic_ref,
    _semantic_type_ref,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    SemanticTypeSignature,
)

_SNAKE_RE_1 = re.compile(r"(.)([A-Z][a-z]+)")
_SNAKE_RE_2 = re.compile(r"([a-z0-9])([A-Z])")


def resolve_semantic_type_signature(
    t: type[SemanticType],
) -> SemanticTypeSignature:
    """Resolve one semantic type into a stable alias-aware structured signature."""

    canonical_ref = _canonical_ref(t)
    return _signature_from_ref(canonical_ref)


def semantic_type_slug(t: type[SemanticType]) -> str:
    """Render the fixed hierarchical slug for one semantic type."""

    canonical_ref = _canonical_ref(t)
    return _slug_from_ref(canonical_ref)


def _canonical_ref(t: type[SemanticType]) -> SemanticRef:
    return _semantic_type_ref(
        cast(type[SemanticType], _resolve_semantic_ref(_semantic_type_ref(t)))
    )


def _signature_from_ref(ref: SemanticRef) -> SemanticTypeSignature:
    if ref.kind == "leaf":
        resolved = cast(type[SemanticType], _resolve_semantic_ref(ref))
        return SemanticTypeSignature(kind="leaf", name=repr(resolved))

    if ref.kind == "seq":
        inner_ref = _require_nested_ref(ref, kind="seq")
        inner_sig = _signature_from_ref(inner_ref)
        return SemanticTypeSignature(
            kind="seq",
            name=f"Seq[{inner_sig.name}]",
            args=(inner_sig,),
        )

    if ref.kind == "target":
        inner_ref = _require_nested_ref(ref, kind="target")
        inner_sig = _signature_from_ref(inner_ref)
        return SemanticTypeSignature(
            kind="target",
            name=f"Target[{inner_sig.name}]",
            args=(inner_sig,),
        )

    if ref.kind == "tensor":
        resolved = cast(type[SemanticType], _resolve_semantic_ref(ref))
        dimension, tensor_data, tensor_structure = _tensor_parts(ref)
        return SemanticTypeSignature(
            kind="tensor",
            name=repr(resolved),
            tensor_dimension=dimension,
            tensor_data=tensor_data,
            tensor_structure=tensor_structure,
        )

    raise TypeError(f"Unsupported semantic ref kind: {ref.kind!r}.")


def _slug_from_ref(ref: SemanticRef) -> str:
    if ref.kind == "leaf":
        resolved = cast(type[SemanticType], _resolve_semantic_ref(ref))
        return _snake_case_name(repr(resolved))

    if ref.kind == "seq":
        inner_ref = _require_nested_ref(ref, kind="seq")
        return f"seq_of_{_slug_from_ref(inner_ref)}"

    if ref.kind == "target":
        inner_ref = _require_nested_ref(ref, kind="target")
        return f"target_of_{_slug_from_ref(inner_ref)}"

    if ref.kind == "tensor":
        resolved = cast(type[SemanticType], _resolve_semantic_ref(ref))
        display_name = repr(resolved)
        if not display_name.startswith("Tensor["):
            return _snake_case_name(display_name)
        dimension, tensor_data, tensor_structure = _tensor_parts(ref)
        return (
            f"tensor_{dimension if dimension is not None else 'any'}_"
            f"{(tensor_data or 'any').lower()}_"
            f"{(tensor_structure or 'any').lower()}"
        )

    raise TypeError(f"Unsupported semantic ref kind: {ref.kind!r}.")


def _require_nested_ref(ref: SemanticRef, *, kind: str) -> SemanticRef:
    if len(ref.args) != 1 or not isinstance(ref.args[0], SemanticRef):
        raise TypeError(f"Invalid {kind} semantic ref payload: {ref.args!r}.")
    return ref.args[0]


def _tensor_parts(ref: SemanticRef) -> tuple[int | None, str | None, str | None]:
    if len(ref.args) != 3:
        raise TypeError(f"Invalid tensor semantic ref payload: {ref.args!r}.")
    dimension = ref.args[0]
    tensor_data = ref.args[1]
    tensor_structure = ref.args[2]
    if dimension is not None and not isinstance(dimension, int):
        raise TypeError(f"Invalid tensor dimension: {dimension!r}.")
    if tensor_data is not None and not isinstance(tensor_data, str):
        raise TypeError(f"Invalid tensor data kind: {tensor_data!r}.")
    if tensor_structure is not None and not isinstance(tensor_structure, str):
        raise TypeError(f"Invalid tensor structure kind: {tensor_structure!r}.")
    return dimension, tensor_data, tensor_structure


def _snake_case_name(value: str) -> str:
    collapsed = value.replace("[", "_").replace("]", "").replace(",", "_")
    collapsed = collapsed.replace(" ", "_").replace("-", "_")
    collapsed = _SNAKE_RE_1.sub(r"\1_\2", collapsed)
    collapsed = _SNAKE_RE_2.sub(r"\1_\2", collapsed)
    collapsed = re.sub(r"[^a-zA-Z0-9_]+", "_", collapsed)
    collapsed = re.sub(r"_+", "_", collapsed).strip("_")
    return collapsed.lower()
