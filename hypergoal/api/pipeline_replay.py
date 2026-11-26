"""Helpers for replaying persisted pipeline step definitions safely."""

from __future__ import annotations

from collections.abc import Mapping
import importlib

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.registry import get_algorithm
from hypergoal.optimization.search.result import JsonValue


def normalize_pipeline_step_params_for_replay(
    *,
    module_name: str,
    step_name: str,
    params: Mapping[str, JsonValue],
    field: str,
) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
    """Normalize persisted params through the owning algorithm replay hook."""

    cls = _resolve_algorithm_class(module_name=module_name, name=step_name)
    if cls is None:
        return dict(params), []
    return cls.normalize_replay_params(params=params, field=field)


def normalize_json_value_for_replay(*, value: JsonValue, field: str) -> JsonValue:
    """Normalize nested replay payloads such as algorithm descriptors recursively."""

    if isinstance(value, list):
        return [
            normalize_json_value_for_replay(value=item, field=f"{field}[]")
            for item in value
        ]
    if not isinstance(value, Mapping):
        return value

    descriptor_algorithm = value.get("algorithm")
    descriptor_params = value.get("params")
    if isinstance(descriptor_algorithm, str) and isinstance(descriptor_params, Mapping):
        module_name, step_name = _split_algorithm_fqcn(
            descriptor_algorithm, field=f"{field}['algorithm']"
        )
        normalized_params, _legacy_actions = normalize_pipeline_step_params_for_replay(
            module_name=module_name,
            step_name=step_name,
            params=descriptor_params,
            field=f"{field}['params']",
        )
        out = {
            key: normalize_json_value_for_replay(
                value=item,
                field=f"{field}[{key!r}]",
            )
            for key, item in value.items()
        }
        out["params"] = {
            key: normalize_json_value_for_replay(
                value=item,
                field=f"{field}['params'][{key!r}]",
            )
            for key, item in normalized_params.items()
        }
        return out

    return {
        key: normalize_json_value_for_replay(
            value=item,
            field=f"{field}[{key!r}]",
        )
        for key, item in value.items()
    }


def _resolve_algorithm_class(*, module_name: str, name: str) -> type[Algorithm] | None:
    resolved = _try_resolve_algorithm_via_module(module_name=module_name, name=name)
    if resolved is not None:
        return resolved

    by_registry = get_algorithm(name)
    if by_registry is not None:
        return by_registry

    return None


def _try_resolve_algorithm_via_module(
    *, module_name: str, name: str
) -> type[Algorithm] | None:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        return None

    current: object = module
    for part in name.split("."):
        if not part or not hasattr(current, part):
            return None
        current = getattr(current, part)

    if not isinstance(current, type) or not issubclass(current, Algorithm):
        return None
    return current


def _split_algorithm_fqcn(value: str, *, field: str) -> tuple[str, str]:
    module_name, separator, name = value.rpartition(".")
    if not separator or not module_name or not name:
        raise ValueError(
            f"{field} must be a fully qualified class name string (got {value!r})."
        )
    return module_name, name


__all__ = [
    "normalize_json_value_for_replay",
    "normalize_pipeline_step_params_for_replay",
]
