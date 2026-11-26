"""Public search-space definition and resolution for AutoML API."""

from __future__ import annotations

from dataclasses import dataclass
import re
from re import Pattern
from typing import Sequence

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.registry import AlgorithmEntry, get_registry


@dataclass(frozen=True, slots=True)
class SearchSpace:
    """Search-space filters over the registry (or explicit algorithms)."""

    algorithms: tuple[type[Algorithm], ...] | None
    include_tags: frozenset[str]
    exclude_tags: frozenset[str]
    include_regex: tuple[str, ...]
    exclude_regex: tuple[str, ...]

    def __init__(
        self,
        *,
        algorithms: Sequence[type[Algorithm]] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        include_regex: Sequence[str] | None = None,
        exclude_regex: Sequence[str] | None = None,
    ) -> None:
        algorithms_tuple = tuple(algorithms) if algorithms is not None else None
        if algorithms_tuple is not None:
            for algorithm_cls in algorithms_tuple:
                if not isinstance(algorithm_cls, type) or not issubclass(
                    algorithm_cls, Algorithm
                ):
                    raise TypeError(
                        "SearchSpace.algorithms must contain Algorithm subclasses "
                        f"(got {algorithm_cls!r})."
                    )

        object.__setattr__(self, "algorithms", algorithms_tuple)
        object.__setattr__(self, "include_tags", frozenset(include_tags or ()))
        object.__setattr__(self, "exclude_tags", frozenset(exclude_tags or ()))
        object.__setattr__(self, "include_regex", tuple(include_regex or ()))
        object.__setattr__(self, "exclude_regex", tuple(exclude_regex or ()))

    def resolve(
        self,
        *,
        registry: dict[str, AlgorithmEntry] | None = None,
    ) -> tuple[list[type[Algorithm]], dict[str, object]]:
        """Resolve algorithms and return selection metadata."""

        registry_map = registry if registry is not None else get_registry()
        names_by_cls = {entry.cls: entry.name for entry in registry_map.values()}
        tags_by_cls = {entry.cls: entry.tags for entry in registry_map.values()}

        if self.algorithms is None:
            source = "auto_registry"
            candidates = [entry.cls for entry in registry_map.values()]
            algorithm_filter: list[str] = []
        else:
            source = "explicit"
            candidates = list(self.algorithms)
            algorithm_filter = [
                names_by_cls.get(cls, cls.__name__) for cls in candidates
            ]

        include_patterns = _compile_patterns(
            self.include_regex, field_name="include_regex"
        )
        exclude_patterns = _compile_patterns(
            self.exclude_regex, field_name="exclude_regex"
        )

        selected: list[type[Algorithm]] = []
        seen: set[type[Algorithm]] = set()
        for algorithm_cls in candidates:
            if algorithm_cls in seen:
                continue

            name = names_by_cls.get(algorithm_cls, algorithm_cls.__name__)
            tags = tags_by_cls.get(algorithm_cls, frozenset())

            if self.include_tags and tags.isdisjoint(self.include_tags):
                continue
            if self.exclude_tags and not tags.isdisjoint(self.exclude_tags):
                continue

            include_match = True
            if include_patterns:
                include_match = any(
                    pattern.search(name) for pattern in include_patterns
                )
            exclude_match = any(pattern.search(name) for pattern in exclude_patterns)

            # Exclude takes precedence if both include and exclude match.
            if not include_match or exclude_match:
                continue

            selected.append(algorithm_cls)
            seen.add(algorithm_cls)

        metadata: dict[str, object] = {
            "algorithms": algorithm_filter,
            "include_tags": sorted(self.include_tags),
            "exclude_tags": sorted(self.exclude_tags),
            "include_regex": list(self.include_regex),
            "exclude_regex": list(self.exclude_regex),
            "resolved_algorithm_names": [
                names_by_cls.get(algorithm_cls, algorithm_cls.__name__)
                for algorithm_cls in selected
            ],
            "resolution_source": source,
        }
        return selected, metadata


def _compile_patterns(
    values: Sequence[str], *, field_name: str
) -> tuple[Pattern[str], ...]:
    patterns: list[Pattern[str]] = []
    for value in values:
        try:
            patterns.append(re.compile(value))
        except re.error as exc:
            raise ValueError(
                f"Invalid regex in SearchSpace.{field_name}: {value!r}."
            ) from exc
    return tuple(patterns)
