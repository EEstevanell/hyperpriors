"""SearchResult and Pareto archive utilities."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import inspect
import json
from dataclasses import dataclass
from typing import TypeAlias, cast

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.pipeline import Pipeline
from hypergoal.optimization.sampling.trace import SamplerTrace
from hypergoal.optimization.search.selectors.nsga2 import dominates

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def _algorithm_instance_json(
    algorithm: Algorithm, *, seen: set[int]
) -> dict[str, JsonValue]:
    cls = type(algorithm)
    fqcn = f"{cls.__module__}.{cls.__qualname__}"

    obj_id = id(algorithm)
    if obj_id in seen:
        return {"algorithm": fqcn, "params": {"__cycle__": True}}

    seen.add(obj_id)
    try:
        params = _algorithm_param_snapshot(algorithm, seen=seen)
    finally:
        seen.remove(obj_id)
    return {"algorithm": fqcn, "params": params}


def _jsonify(value: object, *, seen: set[int] | None = None) -> JsonValue:
    if seen is None:
        seen = set()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Algorithm):
        return _algorithm_instance_json(value, seen=seen)
    if inspect.isclass(value):
        return {
            "class": f"{value.__module__}.{value.__qualname__}",
        }
    if isinstance(value, (list, tuple)):
        return [_jsonify(v, seen=seen) for v in value]
    if isinstance(value, dict):
        out: dict[str, JsonValue] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"Only string keys are supported in JSON snapshots (got {k!r})."
                )
            out[k] = _jsonify(v, seen=seen)
        return out
    raise TypeError(
        f"Value is not JSON-serializable for stable fingerprinting: {type(value)}"
    )


def _algorithm_param_snapshot(
    algorithm: object, *, seen: set[int] | None = None
) -> dict[str, JsonValue]:
    """Return a stable, small snapshot of constructor parameters.

    Convention:
    - Only include values for names that appear in ``__init__`` signature.
    - Values must be JSON-serializable (fail explicitly otherwise).
    """

    init = getattr(type(algorithm), "__init__", None)
    if init is None:
        return {}
    try:
        sig = inspect.signature(init)
    except (TypeError, ValueError):
        return {}

    explicit_params = _explicit_constructor_snapshot(
        algorithm=algorithm,
        sig=sig,
        seen=seen,
    )
    if explicit_params is not None:
        return explicit_params

    params: dict[str, JsonValue] = {}
    if seen is None:
        seen = set()
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.kind in {p.VAR_POSITIONAL, p.VAR_KEYWORD}:
            continue
        if not hasattr(algorithm, name):
            continue
        value = getattr(algorithm, name)
        params[name] = _jsonify(value, seen=seen)
    return params


def _explicit_constructor_snapshot(
    *,
    algorithm: object,
    sig: inspect.Signature,
    seen: set[int] | None,
) -> dict[str, JsonValue] | None:
    raw_params = getattr(algorithm, "_constructor_kwargs", None)
    if raw_params is None:
        return None
    if not isinstance(raw_params, Mapping):
        raise TypeError(
            "_constructor_kwargs must be a mapping when provided for pipeline snapshots."
        )

    if seen is None:
        seen = set()

    params: dict[str, JsonValue] = {}
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.kind in {p.VAR_POSITIONAL, p.VAR_KEYWORD}:
            continue
        if name not in raw_params:
            continue
        params[name] = _jsonify(raw_params[name], seen=seen)
    return params


def pipeline_snapshot(pipeline: Pipeline) -> tuple[str, str, dict[str, JsonValue]]:
    """Return (pipeline_repr, pipeline_hash, pipeline_json).

    The representation is human-oriented; the hash is a stable identifier for deduplication.
    """

    steps = pipeline.steps
    parts: list[str] = []
    fingerprint_steps: list[dict[str, JsonValue]] = []
    algorithms_json: list[JsonValue] = []

    for step in steps:
        cls = type(step)
        fqcn = f"{cls.__module__}.{cls.__qualname__}"
        params = _algorithm_param_snapshot(step)
        if params:
            param_str = ", ".join(f"{k}={params[k]!r}" for k in sorted(params))
            parts.append(f"{cls.__name__}({param_str})")
        else:
            parts.append(cls.__name__)
        fingerprint_steps.append({"cls": fqcn, "params": params})
        algorithms_json.append(
            cast(
                JsonValue,
                {
                    "name": cls.__qualname__,
                    "module": cls.__module__,
                    "params": params,
                },
            )
        )

    rep = " -> ".join(parts) if parts else "<empty-pipeline>"
    payload = json.dumps(
        {"steps": fingerprint_steps}, sort_keys=True, ensure_ascii=False
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    pipeline_json: dict[str, JsonValue] = {"algorithms": algorithms_json}
    return rep, digest, pipeline_json


def pipeline_identity(pipeline: Pipeline) -> tuple[str, str]:
    """Backward-compatible helper returning (pipeline_repr, pipeline_hash)."""

    rep, digest, _ = pipeline_snapshot(pipeline)
    return rep, digest


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One element of the returned Pareto front."""

    pipeline: Pipeline
    fitness: tuple[float, ...]
    generation: int

    pipeline_repr: str
    pipeline_hash: str
    evaluation_id: str
    source: str
    sampler_trace: SamplerTrace

    def dominates(self, other: "SearchResult", maximize: tuple[bool, ...]) -> bool:
        return dominates(self.fitness, other.fitness, maximize)
