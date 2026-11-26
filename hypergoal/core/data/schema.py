"""Data schema abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Type

from hypergoal.core.typesystem.base import SemanticType


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """A schema entry mapping a column name to a semantic type."""

    name: str
    semantic_type: Type[SemanticType]

    def __post_init__(self) -> None:
        if not issubclass(self.semantic_type, SemanticType):
            raise TypeError(
                f"FieldSpec.semantic_type must be a SemanticType (got {self.semantic_type!r})."
            )


@dataclass(frozen=True, slots=True)
class DataSchema:
    """Mapping from dataset columns to semantic types."""

    fields: Mapping[str, FieldSpec]

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("DataSchema.fields must not be empty.")

        for name, spec in self.fields.items():
            if name != spec.name:
                raise ValueError(
                    f"DataSchema field key '{name}' must match FieldSpec.name "
                    f"'{spec.name}'."
                )

    def semantic_types(self) -> set[type[SemanticType]]:
        """Return the set of semantic types declared in the schema."""

        return {field.semantic_type for field in self.fields.values()}

    def require(self, name: str) -> FieldSpec:
        """Return the FieldSpec for `name`, raising KeyError if missing."""

        try:
            return self.fields[name]
        except KeyError as e:
            available = ", ".join(sorted(self.fields))
            raise KeyError(f"Unknown field '{name}'. Available: [{available}].") from e
