"""Helpers for resolving semantically filtered transformers search surfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hypergoal.api import SearchSpace
from hypergoal.core.registry import AlgorithmEntry, get_registry


@dataclass(frozen=True, slots=True)
class ResolvedTransformersSearchSurface:
    """Resolved wrapper/base-model inventories plus provenance for one search surface."""

    search_space: SearchSpace
    search_space_metadata: dict[str, object]
    wrapper_inventory: list[dict[str, object]]
    base_model_space: SearchSpace
    base_model_space_metadata: dict[str, object]
    base_model_inventory: list[dict[str, object]]
    selector_tags: dict[str, list[str]]
    contrib_provenance: dict[str, object]

    def summary_payload(self) -> dict[str, object]:
        """Return a JSON-safe payload suitable for benchmark summary artifacts."""

        return {
            "wrapper_selection": dict(self.search_space_metadata),
            "wrapper_inventory": list(self.wrapper_inventory),
            "base_model_selection": dict(self.base_model_space_metadata),
            "base_model_inventory": list(self.base_model_inventory),
            "selector_tags": dict(self.selector_tags),
            "contrib_provenance": dict(self.contrib_provenance),
        }


def register_transformers_finetune_wrappers() -> dict[str, object]:
    """Register finetune wrappers and return manifest-backed contrib provenance."""

    try:
        import hypergoal_transformers
        from hypergoal_transformers.catalog import (
            default_manifest_path,
            default_manifest_report_path,
        )

        hypergoal_transformers.register_finetune_wrappers()
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing transformers contrib. Install it with "
            "`python scripts/install_contrib.py --contrib transformers` "
            "from the repository root, or use `environment.contrib.transformers.yml`."
        ) from exc
    except ImportError as exc:
        raise ImportError(
            "Transformers finetune wrappers require extra deps (e.g. peft). "
            "Install with `pip install -e ./hypergoal_transformers[finetune]` "
            "or use the contrib environment."
        ) from exc

    package_root = Path(hypergoal_transformers.__file__).resolve().parent
    manifest_path = default_manifest_path()
    manifest_report_path = default_manifest_report_path()
    return {
        "package": "hypergoal_transformers",
        "package_root": str(package_root),
        "manifest_path": str(manifest_path),
        "manifest_exists": manifest_path.exists(),
        "manifest_report_path": str(manifest_report_path),
        "manifest_report_exists": manifest_report_path.exists(),
    }


def resolve_transformers_search_surface(
    *,
    search_space: SearchSpace,
    base_model_space: SearchSpace,
    selector_tags: Mapping[str, Sequence[str]],
    contrib_provenance: Mapping[str, object],
    registry: Mapping[str, AlgorithmEntry] | None = None,
) -> ResolvedTransformersSearchSurface:
    """Resolve wrapper/base-model inventories for one semantically filtered surface."""

    registry_map = dict(get_registry() if registry is None else registry)
    wrappers, search_metadata = search_space.resolve(registry=registry_map)
    if not wrappers:
        raise ValueError(
            "Transformers finetune search space resolved no eligible top-level wrappers."
        )

    base_models, base_model_metadata = base_model_space.resolve(registry=registry_map)
    if not base_models:
        raise ValueError(
            "Transformers finetune search space resolved no eligible base models."
        )

    return ResolvedTransformersSearchSurface(
        search_space=search_space,
        search_space_metadata=search_metadata,
        wrapper_inventory=_serialize_inventory(
            registry_map=registry_map,
            algorithms=wrappers,
        ),
        base_model_space=base_model_space,
        base_model_space_metadata=base_model_metadata,
        base_model_inventory=_serialize_inventory(
            registry_map=registry_map,
            algorithms=base_models,
        ),
        selector_tags={
            key: [str(value) for value in values]
            for key, values in sorted(selector_tags.items())
        },
        contrib_provenance=dict(contrib_provenance),
    )


def _serialize_inventory(
    *,
    registry_map: Mapping[str, AlgorithmEntry],
    algorithms: Sequence[type],
) -> list[dict[str, object]]:
    names_by_cls = {entry.cls: entry.name for entry in registry_map.values()}
    entries_by_name = {entry.name: entry for entry in registry_map.values()}
    serialized: list[dict[str, object]] = []
    for algorithm_cls in algorithms:
        entry_name = names_by_cls.get(algorithm_cls, algorithm_cls.__name__)
        entry = entries_by_name.get(entry_name)
        if entry is None:
            entry = AlgorithmEntry(
                cls=algorithm_cls,
                name=entry_name,
                description="",
                tags=frozenset(),
            )
        serialized.append(_serialize_algorithm_entry(entry))
    return serialized


def _serialize_algorithm_entry(entry: AlgorithmEntry) -> dict[str, object]:
    cls = entry.cls
    resource_modes_supported = getattr(cls, "resource_modes_supported", None)
    payload: dict[str, object] = {
        "algorithm_name": entry.name,
        "module": cls.__module__,
        "qualname": cls.__qualname__,
        "description": entry.description,
        "tags": sorted(entry.tags),
    }
    model_name = getattr(cls, "model_name", None)
    if isinstance(model_name, str) and model_name:
        payload["model_name"] = model_name
    family = getattr(cls, "family", None)
    if isinstance(family, str) and family:
        payload["family"] = family
    parameter_count = getattr(cls, "parameter_count", None)
    if isinstance(parameter_count, int):
        payload["parameter_count"] = parameter_count
    context_window = getattr(cls, "context_window", None)
    if isinstance(context_window, int):
        payload["context_window"] = context_window
    if resource_modes_supported is not None:
        payload["resource_modes_supported"] = [
            str(item) for item in list(resource_modes_supported)
        ]
    return payload


__all__ = [
    "ResolvedTransformersSearchSurface",
    "register_transformers_finetune_wrappers",
    "resolve_transformers_search_surface",
]
