"""Algorithm registry.

Explicit, decorator-based registration is the only supported mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from hypergoal.core.algorithms import Algorithm

PIPE_SENTINEL_START = "__START__"
PIPE_SENTINEL_END = "__END__"
_RESERVED_ALGORITHM_NAMES: frozenset[str] = frozenset(
    {PIPE_SENTINEL_START, PIPE_SENTINEL_END}
)


@dataclass(frozen=True, slots=True)
class AlgorithmEntry:
    """A registered algorithm class with metadata."""

    cls: type[Algorithm]
    name: str
    description: str = ""
    tags: frozenset[str] = field(default_factory=frozenset)


_REGISTRY: dict[str, AlgorithmEntry] = {}
_ALIASES: dict[str, str] = {}


def _fqcn(cls: type[object]) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register_algorithm(
    *, description: str = "", tags: list[str] | None = None
) -> Callable[[type], type]:
    """Decorator registering an algorithm class."""

    def decorator(cls: type) -> type:
        # Basic validation: we require Algorithm contract.
        if not issubclass(cls, Algorithm):
            raise TypeError(
                "@register_algorithm can only be applied to Algorithm subclasses "
                f"(got {cls.__module__}.{cls.__name__})."
            )

        name = cls.__name__
        if name in _RESERVED_ALGORITHM_NAMES:
            raise ValueError(
                f"Algorithm name {name!r} is reserved for internal sampling sentinels. "
                f"Choose a different class name (reserved={sorted(_RESERVED_ALGORITHM_NAMES)!r})."
            )
        if name in _REGISTRY:
            existing = _REGISTRY[name].cls
            raise ValueError(
                f"Algorithm '{name}' is already registered. "
                f"Existing: {_fqcn(existing)}; Attempted: {_fqcn(cls)}."
            )

        entry = AlgorithmEntry(
            cls=cls,
            name=name,
            description=description,
            tags=frozenset(tags or []),
        )
        _REGISTRY[name] = entry
        return cls

    return decorator


def register_algorithm_alias(alias: str, target: str | type[Algorithm]) -> None:
    """Register a backwards-compatible alias for a canonical algorithm name."""

    alias_name = alias.strip()
    if not alias_name:
        raise ValueError("alias must be a non-empty string.")
    if alias_name in _RESERVED_ALGORITHM_NAMES:
        raise ValueError(
            f"alias {alias_name!r} is reserved for internal sampling sentinels."
        )

    target_name = target.__name__ if isinstance(target, type) else str(target).strip()
    if not target_name:
        raise ValueError("target must resolve to a non-empty algorithm name.")
    if target_name in _RESERVED_ALGORITHM_NAMES:
        raise ValueError(
            f"target {target_name!r} is reserved for internal sampling sentinels."
        )
    if target_name not in _REGISTRY:
        raise ValueError(f"Cannot alias unknown algorithm '{target_name}'.")

    if alias_name in _REGISTRY and alias_name != target_name:
        raise ValueError(
            f"Alias '{alias_name}' conflicts with an existing algorithm name."
        )

    existing = _ALIASES.get(alias_name)
    if existing is not None and existing != target_name:
        raise ValueError(
            f"Alias '{alias_name}' already points to '{existing}', not '{target_name}'."
        )
    _ALIASES[alias_name] = target_name


def get_registry() -> dict[str, AlgorithmEntry]:
    """Return a defensive copy of the registry."""

    return dict(_REGISTRY)


def get_algorithms() -> list[type[Algorithm]]:
    """Return all registered algorithm classes."""

    return [entry.cls for entry in _REGISTRY.values()]


def get_algorithm(name: str) -> type[Algorithm] | None:
    """Return a specific registered algorithm class by name."""

    entry = _REGISTRY.get(name)
    if entry is not None:
        return entry.cls
    alias_target = _ALIASES.get(name)
    if alias_target is None:
        return None
    aliased = _REGISTRY.get(alias_target)
    return aliased.cls if aliased is not None else None


def filter_algorithms(
    *,
    tags: set[str] | None = None,
    input_type: type | None = None,
    output_type: type | None = None,
) -> list[type[Algorithm]]:
    """Filter registered algorithms by tags and/or I/O type compatibility."""

    results: list[type[Algorithm]] = []
    for entry in _REGISTRY.values():
        if tags is not None and not tags.issubset(entry.tags):
            continue

        if input_type is not None and not entry.cls.is_compatible_with([input_type]):
            continue

        if output_type is not None and not issubclass(
            entry.cls.output_type(), output_type
        ):
            continue

        results.append(entry.cls)
    return results
