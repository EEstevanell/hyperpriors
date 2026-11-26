"""Canonical structured pipeline serialization for API-level inference workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib

from hypergoal.api.pipeline_replay import (
    normalize_json_value_for_replay,
    normalize_pipeline_step_params_for_replay,
)
from hypergoal.core.algorithms import Algorithm
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.registry import get_algorithm
from hypergoal.optimization.search.result import JsonValue, pipeline_snapshot

PIPELINE_SPEC_SCHEMA_VERSION = "hypergoal.pipeline_spec.v1"


@dataclass(frozen=True, slots=True)
class PipelineStepSpec:
    """One pipeline step in canonical structured form."""

    module: str
    name: str
    params: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class PipelineSpec:
    """Versioned, deterministic schema for persisted pipeline definitions."""

    schema_version: str
    steps: list[PipelineStepSpec]


class PipelineCodec:
    """Convert runtime pipelines to/from canonical structured specs."""

    @staticmethod
    def to_spec(pipeline: Pipeline) -> PipelineSpec:
        """Serialize a runtime pipeline into a canonical spec."""

        if not isinstance(pipeline, Pipeline):
            raise TypeError(
                f"pipeline must be a Pipeline instance (got {type(pipeline)!r})."
            )
        _, _, pipeline_json = pipeline_snapshot(pipeline)
        return PipelineCodec.spec_from_pipeline_json(pipeline_json)

    @staticmethod
    def from_spec(spec: PipelineSpec) -> Pipeline:
        """Restore a runtime pipeline from canonical spec."""

        if not isinstance(spec, PipelineSpec):
            raise TypeError(
                f"spec must be a PipelineSpec instance (got {type(spec)!r})."
            )
        if spec.schema_version != PIPELINE_SPEC_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported PipelineSpec schema_version. "
                f"Expected {PIPELINE_SPEC_SCHEMA_VERSION!r}, got {spec.schema_version!r}."
            )
        if not spec.steps:
            raise ValueError("PipelineSpec.steps must include at least one step.")

        steps: list[Algorithm] = []
        for index, step in enumerate(spec.steps):
            if not isinstance(step, PipelineStepSpec):
                raise ValueError(
                    "PipelineSpec.steps entries must be PipelineStepSpec instances "
                    f"(invalid entry at index {index})."
                )
            step_cls = _resolve_algorithm_class(module_name=step.module, name=step.name)
            normalized_params, _legacy_actions = (
                normalize_pipeline_step_params_for_replay(
                    module_name=step.module,
                    step_name=step.name,
                    params=step.params,
                    field=f"steps[{index}].params",
                )
            )
            resolved_params = {
                key: _decode_param(
                    normalize_json_value_for_replay(
                        value=value,
                        field=f"steps[{index}].params[{key!r}]",
                    ),
                    field=f"steps[{index}].params[{key!r}]",
                )
                for key, value in normalized_params.items()
            }
            try:
                algorithm = step_cls(**resolved_params)
            except TypeError as exc:
                raise ValueError(
                    "Invalid constructor parameters for pipeline step "
                    f"{step.module}.{step.name}: {exc}"
                ) from exc
            steps.append(algorithm)
        return Pipeline(steps=steps)

    @staticmethod
    def spec_to_dict(spec: PipelineSpec) -> dict[str, JsonValue]:
        """Convert a `PipelineSpec` into a JSON-serializable dictionary."""

        if not isinstance(spec, PipelineSpec):
            raise TypeError(
                f"spec must be a PipelineSpec instance (got {type(spec)!r})."
            )
        steps_payload: list[JsonValue] = []
        for index, step in enumerate(spec.steps):
            if not isinstance(step, PipelineStepSpec):
                raise ValueError(
                    "PipelineSpec.steps entries must be PipelineStepSpec instances "
                    f"(invalid entry at index {index})."
                )
            steps_payload.append(
                {
                    "module": step.module,
                    "name": step.name,
                    "params": dict(step.params),
                }
            )
        return {
            "schema_version": spec.schema_version,
            "steps": steps_payload,
        }

    @staticmethod
    def spec_from_dict(payload: Mapping[str, object]) -> PipelineSpec:
        """Parse a `PipelineSpec` from JSON payload."""

        schema_version = payload.get("schema_version")
        if not isinstance(schema_version, str) or not schema_version:
            raise ValueError("PipelineSpec payload must include string schema_version.")

        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
            raise ValueError("PipelineSpec payload field 'steps' must be a list.")

        steps: list[PipelineStepSpec] = []
        for index, raw_step in enumerate(raw_steps):
            if not isinstance(raw_step, Mapping):
                raise ValueError(f"steps[{index}] must be an object.")
            module_name = raw_step.get("module")
            if not isinstance(module_name, str) or not module_name:
                raise ValueError(f"steps[{index}].module must be a non-empty string.")
            name = raw_step.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"steps[{index}].name must be a non-empty string.")
            raw_params = raw_step.get("params")
            if not isinstance(raw_params, Mapping):
                raise ValueError(f"steps[{index}].params must be an object.")
            ensured_params = _ensure_json_mapping(
                raw_params,
                field=f"steps[{index}].params",
            )
            params, _legacy_actions = normalize_pipeline_step_params_for_replay(
                module_name=module_name,
                step_name=name,
                params=ensured_params,
                field=f"steps[{index}].params",
            )
            params = {
                key: normalize_json_value_for_replay(
                    value=value,
                    field=f"steps[{index}].params[{key!r}]",
                )
                for key, value in params.items()
            }
            steps.append(PipelineStepSpec(module=module_name, name=name, params=params))
        return PipelineSpec(schema_version=schema_version, steps=steps)

    @staticmethod
    def spec_from_pipeline_json(pipeline_json: Mapping[str, object]) -> PipelineSpec:
        """Convert persisted evidence-style `pipeline_json` into `PipelineSpec`."""

        algorithms = pipeline_json.get("algorithms")
        if not isinstance(algorithms, Sequence) or isinstance(algorithms, (str, bytes)):
            raise ValueError("pipeline_json.algorithms must be a list.")

        steps: list[PipelineStepSpec] = []
        for index, item in enumerate(algorithms):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"pipeline_json.algorithms[{index}] must be an object."
                )
            module_name = item.get("module")
            if not isinstance(module_name, str) or not module_name:
                raise ValueError(
                    f"pipeline_json.algorithms[{index}].module must be a non-empty string."
                )
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"pipeline_json.algorithms[{index}].name must be a non-empty string."
                )
            raw_params = item.get("params")
            if not isinstance(raw_params, Mapping):
                raise ValueError(
                    f"pipeline_json.algorithms[{index}].params must be an object."
                )
            ensured_params = _ensure_json_mapping(
                raw_params,
                field=f"pipeline_json.algorithms[{index}].params",
            )
            params, _legacy_actions = normalize_pipeline_step_params_for_replay(
                module_name=module_name,
                step_name=name,
                params=ensured_params,
                field=f"pipeline_json.algorithms[{index}].params",
            )
            params = {
                key: normalize_json_value_for_replay(
                    value=value,
                    field=f"pipeline_json.algorithms[{index}].params[{key!r}]",
                )
                for key, value in params.items()
            }
            steps.append(PipelineStepSpec(module=module_name, name=name, params=params))

        return PipelineSpec(schema_version=PIPELINE_SPEC_SCHEMA_VERSION, steps=steps)


def _ensure_json_mapping(
    payload: Mapping[object, object], *, field: str
) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    for raw_key, raw_value in payload.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"{field} keys must be strings.")
        out[raw_key] = _ensure_json_value(raw_value, field=f"{field}[{raw_key!r}]")
    return out


def _ensure_json_value(value: object, *, field: str) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_ensure_json_value(item, field=f"{field}[]") for item in value]
    if isinstance(value, Mapping):
        return _ensure_json_mapping(value, field=field)
    raise ValueError(f"{field} must be JSON-serializable.")


def _decode_param(value: JsonValue, *, field: str) -> object:
    if isinstance(value, list):
        return [_decode_param(item, field=f"{field}[]") for item in value]
    if not isinstance(value, dict):
        return value

    algorithm_descriptor = _decode_algorithm_descriptor(value, field=field)
    if algorithm_descriptor is not None:
        return algorithm_descriptor

    class_descriptor = _decode_class_descriptor(value, field=field)
    if class_descriptor is not None:
        return class_descriptor

    return {
        key: _decode_param(item, field=f"{field}[{key!r}]")
        for key, item in value.items()
    }


def _decode_algorithm_descriptor(
    payload: dict[str, JsonValue], *, field: str
) -> Algorithm | None:
    raw_algorithm = payload.get("algorithm")
    raw_params = payload.get("params")
    if not isinstance(raw_algorithm, str):
        return None
    if not isinstance(raw_params, dict):
        raise ValueError(f"{field}.params must be an object for algorithm descriptors.")

    module_name, name = _split_fqcn(raw_algorithm, field=f"{field}.algorithm")
    cls = _resolve_algorithm_class(module_name=module_name, name=name)

    normalized_raw_params, _legacy_actions = normalize_pipeline_step_params_for_replay(
        module_name=module_name,
        step_name=name,
        params=raw_params,
        field=f"{field}.params",
    )

    params: dict[str, object] = {}
    for key, item in normalized_raw_params.items():
        if not isinstance(key, str):
            raise ValueError(f"{field}.params keys must be strings.")
        params[key] = _decode_param(
            normalize_json_value_for_replay(
                value=item,
                field=f"{field}.params[{key!r}]",
            ),
            field=f"{field}.params[{key!r}]",
        )
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(
            f"Invalid nested algorithm params for {raw_algorithm!r}: {exc}"
        ) from exc


def _decode_class_descriptor(
    payload: dict[str, JsonValue], *, field: str
) -> type[object] | None:
    if set(payload.keys()) != {"class"}:
        return None
    raw_class = payload.get("class")
    if not isinstance(raw_class, str):
        raise ValueError(f"{field}.class must be a fully qualified class name string.")
    module_name, name = _split_fqcn(raw_class, field=f"{field}.class")
    return _resolve_object_from_module(module_name=module_name, name=name, field=field)


def _resolve_algorithm_class(*, module_name: str, name: str) -> type[Algorithm]:
    resolved = _try_resolve_algorithm_via_module(module_name=module_name, name=name)
    if resolved is not None:
        return resolved

    by_registry = get_algorithm(name)
    if by_registry is not None:
        return by_registry

    raise ValueError(
        "Unknown algorithm in PipelineSpec: "
        f"{module_name}.{name}. Ensure the algorithm is importable and registered "
        "(install and import the matching contrib package if needed)."
    )


def _try_resolve_algorithm_via_module(
    *, module_name: str, name: str
) -> type[Algorithm] | None:
    try:
        resolved = _resolve_object_from_module(
            module_name=module_name,
            name=name,
            field=f"{module_name}.{name}",
        )
    except ValueError:
        return None
    if not isinstance(resolved, type) or not issubclass(resolved, Algorithm):
        return None
    return resolved


def _resolve_object_from_module(
    *, module_name: str, name: str, field: str
) -> type[object]:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Cannot import module {module_name!r} while resolving {field!r}."
        ) from exc

    current: object = module
    for part in name.split("."):
        if not part:
            raise ValueError(f"Invalid dotted name {name!r} in {field!r}.")
        if not hasattr(current, part):
            raise ValueError(
                f"Cannot resolve {field!r}: missing attribute {part!r} in {module_name!r}."
            )
        current = getattr(current, part)

    if not isinstance(current, type):
        raise ValueError(f"{field!r} does not resolve to a class.")
    return current


def _split_fqcn(value: str, *, field: str) -> tuple[str, str]:
    dotted = value.strip()
    if not dotted or "." not in dotted:
        raise ValueError(f"{field} must be a fully qualified class name.")
    parts = dotted.split(".")
    for idx in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:idx]).strip()
        name = ".".join(parts[idx:]).strip()
        if not module_name or not name:
            continue
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        return module_name, name
    raise ValueError(f"{field} must be a fully qualified class name.")
