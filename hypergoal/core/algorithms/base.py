"""Algorithm abstractions.

These types provide:
- a stable contract for algorithm execution (`run`)
- introspection for semantic I/O types via annotations

Adapted from AutoGOAL's `kb/_algorithm.py`.
"""

from __future__ import annotations

import abc
import inspect
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import get_type_hints
from typing import Iterable

if TYPE_CHECKING:
    from hypergoal.optimization.search.result import JsonValue


class Algorithm(abc.ABC):
    """Abstract algorithm interface with introspection helpers."""

    @classmethod
    @abc.abstractmethod
    def input_types(cls) -> tuple[type, ...]:
        """Return ordered semantic input types for `run(...)`."""

    @classmethod
    @abc.abstractmethod
    def input_args(cls) -> tuple[str, ...]:
        """Return ordered argument names for `run(...)` (excluding `self`)."""

    @classmethod
    @abc.abstractmethod
    def output_type(cls) -> type:
        """Return semantic output type for `run(...)`."""

    @abc.abstractmethod
    def run(self, *args: object, **kwargs: object) -> object:
        """Execute the algorithm."""

    @classmethod
    def is_compatible_with(cls, input_types: Iterable[type]) -> bool:
        """Return True iff all required inputs are satisfiable by `input_types`."""
        available = tuple(input_types)
        for needed in cls.input_types():
            if not any(issubclass(having, needed) for having in available):
                return False
        return True


class AlgorithmBase(Algorithm):
    """Base class implementing introspection from type annotations."""

    @classmethod
    def normalize_replay_params(
        cls,
        params: Mapping[str, "JsonValue"],
        *,
        field: str,
    ) -> tuple[dict[str, "JsonValue"], list[dict[str, "JsonValue"]]]:
        """Normalize persisted replay params into constructor-domain values."""

        _ = field
        return dict(params), []

    @classmethod
    def input_types(cls) -> tuple[type, ...]:
        sig = inspect.signature(cls.run)
        try:
            # Evaluates string annotations for module-level algorithms (common when using
            # `from __future__ import annotations`).
            hints = get_type_hints(
                cls.run, globalns=cls.run.__globals__, localns=dict(vars(cls))
            )
        except Exception as e:
            raise TypeError(
                f"{cls.__name__}.run type annotations could not be resolved. "
                "Ensure referenced types are importable in the module namespace."
            ) from e

        out: list[type] = []
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if name not in hints:
                raise TypeError(
                    f"{cls.__name__}.run parameter '{name}' must declare a type annotation."
                )
            out.append(hints[name])
        return tuple(out)

    @classmethod
    def input_args(cls) -> tuple[str, ...]:
        sig = inspect.signature(cls.run)
        return tuple(name for name in sig.parameters if name != "self")

    @classmethod
    def output_type(cls) -> type:
        try:
            hints = get_type_hints(
                cls.run, globalns=cls.run.__globals__, localns=dict(vars(cls))
            )
        except Exception as e:
            raise TypeError(
                f"{cls.__name__}.run return annotation could not be resolved. "
                "Ensure referenced types are importable in the module namespace."
            ) from e

        if "return" not in hints:
            raise TypeError(
                f"{cls.__name__}.run must declare a return annotation (output type)."
            )
        return hints["return"]
