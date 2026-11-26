"""Linear pipeline runtime.

This module implements the linear pipeline semantics.

Key properties:
- Store values by semantic type (dict[type, object]).
- Resolve inputs by semantic subtyping (`issubclass(having, needed)`).
- Fail explicitly on missing inputs or ambiguous resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Iterator, Mapping, Self

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.pipeline.raising import annotate_raising_step
from hypergoal.core.typesystem import Seq, Target, Tensor


class PipelineMode(Enum):
    TRAIN = auto()
    EVAL = auto()


class PipelineMessage(Enum):
    TRAIN = "train"
    EVAL = "eval"
    RESET = "reset"


def _describe_type(t: type) -> str:
    module = getattr(t, "__module__", "<unknown>")
    qualname = getattr(t, "__qualname__", getattr(t, "__name__", repr(t)))
    return f"{module}.{qualname}@0x{id(t):x}"


def _collapse_equivalent_candidates(*, candidates: list[type]) -> list[type]:
    """Collapse semantically equivalent/family-equivalent candidates.

    The resolver keeps the newest candidate when either:
    - both types are semantically equivalent (A <= B and B <= A), or
    - both belong to the same specialized semantic family (e.g., refined
      `Tensor[2, Continuous, Dense]` aliases).
    """

    collapsed: list[type] = []
    for candidate in candidates:
        candidate_family = _semantic_family_key(candidate)
        replaced = False
        for i, existing in enumerate(collapsed):
            existing_family = _semantic_family_key(existing)
            if issubclass(candidate, existing) and issubclass(existing, candidate):
                collapsed[i] = candidate
                replaced = True
                break
            if (
                candidate_family is not None
                and existing_family is not None
                and candidate_family == existing_family
            ):
                collapsed[i] = candidate
                replaced = True
                break
        if not replaced:
            collapsed.append(candidate)
    return collapsed


def _declared_marker_in_mro(candidate: type, marker: str) -> object | None:
    for klass in candidate.__mro__:
        if marker in getattr(klass, "__dict__", {}):
            return getattr(klass, marker)
    return None


def _semantic_family_key(candidate: type) -> tuple[str, object] | None:
    if issubclass(candidate, Tensor):
        flags = _declared_marker_in_mro(candidate, "_TensorImp__flags")
        if flags is not None:
            return ("tensor", flags)
    if issubclass(candidate, Seq):
        internal_type = _declared_marker_in_mro(candidate, "__internal_type__")
        if internal_type is not None:
            return ("seq", internal_type)
    if issubclass(candidate, Target):
        internal_type = _declared_marker_in_mro(candidate, "__internal_type__")
        if internal_type is not None:
            return ("target", internal_type)
    return None


def _pick_most_specific(*, needed: type, candidates: list[type]) -> type:
    """Pick the most specific candidate for `needed`.

    If multiple incomparable candidates satisfy the needed type, fail explicitly.
    """

    if len(candidates) == 1:
        return candidates[0]

    most_specific = [
        c
        for c in candidates
        if all(issubclass(c, other) for other in candidates if other is not c)
    ]
    if len(most_specific) == 1:
        return most_specific[0]

    cand_str = ", ".join(_describe_type(c) for c in candidates)
    raise TypeError(
        f"Ambiguous input resolution for {needed!r}. Candidates: {cand_str}."
    )


def build_input_kwargs(
    algorithm: Algorithm, values: Mapping[type, object]
) -> dict[str, object]:
    """Resolve inputs for an algorithm from a typed store.

    Args:
        algorithm: Algorithm instance.
        values: Store of available values keyed by semantic type.

    Returns:
        Dict mapping run argument names to concrete values.

    Raises:
        TypeError: If a required input cannot be satisfied or resolution is ambiguous.
    """

    result: dict[str, object] = {}
    keys = list(values.keys())

    for name, needed in zip(
        algorithm.input_args(), algorithm.input_types(), strict=True
    ):
        compatible = [having for having in keys if issubclass(having, needed)]
        if not compatible:
            raise TypeError(f"Cannot find compatible input value for {needed!r}.")
        compatible = _collapse_equivalent_candidates(candidates=compatible)
        chosen = _pick_most_specific(needed=needed, candidates=compatible)
        result[name] = values[chosen]

    return result


@dataclass(slots=True)
class Pipeline:
    """Linear pipeline executed left-to-right."""

    steps: list[Algorithm]
    mode: PipelineMode = PipelineMode.EVAL

    def train(self) -> Self:
        self.mode = PipelineMode.TRAIN
        self.send(PipelineMessage.TRAIN)
        return self

    def eval(self) -> Self:
        self.mode = PipelineMode.EVAL
        self.send(PipelineMessage.EVAL)
        return self

    def reset(self) -> Self:
        self.send(PipelineMessage.RESET)
        return self

    def algorithms(self) -> Iterator[Algorithm]:
        return iter(self.steps)

    def send(self, msg: PipelineMessage, *args: object, **kwargs: object) -> None:
        for algorithm in self.algorithms():
            if hasattr(algorithm, msg.value):
                getattr(algorithm, msg.value)(*args, **kwargs)
            elif hasattr(algorithm, "send"):
                algorithm.send(msg.value, *args, **kwargs)  # type: ignore[attr-defined]

    def run(
        self,
        *,
        root_values: Mapping[type, object],
        on_step_start: Callable[[int, Algorithm], None] | None = None,
    ) -> dict[type, object]:
        """Execute the pipeline, returning the typed value store.

        Args:
            root_values: Initial typed values (dataset columns keyed by semantic type).
            on_step_start: Called as `on_step_start(index, step)` right before each step runs.
                It must not raise.

        Raises:
            TypeError: If a step's inputs cannot be resolved.
            BaseException: Whatever a step raises, propagated unchanged and carrying a
                `RaisingStep` record (see `raising_step_of`).
        """

        data: dict[type, object] = dict(root_values)

        for index, step in enumerate(self.steps):
            kwargs = build_input_kwargs(step, data)
            if on_step_start is not None:
                on_step_start(index, step)
            try:
                output = step.run(**kwargs)
            except BaseException as exc:
                annotate_raising_step(exc, index=index, step=step)
                raise
            data[step.output_type()] = output

        return data

    def input_types(self) -> tuple[type, ...]:
        # Minimal introspection: return the union of all required input types.
        seen: list[type] = []
        for step in self.steps:
            for t in step.input_types():
                if t not in seen:
                    seen.append(t)
        return tuple(seen)

    def output_type(self) -> type:
        if not self.steps:
            raise ValueError("Pipeline has no steps.")
        return self.steps[-1].output_type()
