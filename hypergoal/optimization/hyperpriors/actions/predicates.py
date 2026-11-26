"""Bounded predicate AST for Hyperpriors constraints (production v1).

The predicate language is intentionally small and strictly validated:
- no free-form code,
- strict node/depth/args limits,
- deterministic evaluation against explicit inputs (decision trace + pipeline_json).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, TypeAlias

from hypergoal.optimization.hyperpriors.actions.errors import HyperpriorsPredicateError


@dataclass(frozen=True, slots=True)
class PredicateLimits:
    max_ast_nodes: int = 64
    max_ast_depth: int = 6
    max_args_per_node: int = 16
    max_set_size: int = 32
    max_string_len: int = 512


# ---- AST types ----


@dataclass(frozen=True, slots=True)
class ChoiceIn:
    op: Literal["choice_in"]
    target: str
    option_idx: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ValueLt:
    op: Literal["value_lt"]
    target: str
    value: float


@dataclass(frozen=True, slots=True)
class ValueGt:
    op: Literal["value_gt"]
    target: str
    value: float


@dataclass(frozen=True, slots=True)
class ValueInRange:
    op: Literal["value_in_range"]
    target: str
    min: float
    max: float


@dataclass(frozen=True, slots=True)
class PipelineHasAlgorithm:
    op: Literal["pipeline_has_algorithm"]
    algorithm_fqcn: str


@dataclass(frozen=True, slots=True)
class And:
    op: Literal["and"]
    args: tuple["PredicateAst", ...]


@dataclass(frozen=True, slots=True)
class Or:
    op: Literal["or"]
    args: tuple["PredicateAst", ...]


PredicateAst: TypeAlias = (
    ChoiceIn | ValueLt | ValueGt | ValueInRange | PipelineHasAlgorithm | And | Or
)


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    method: str
    target: str
    value: int | float | bool
    n_options: int | None = None


def decision_trace_from_sampler_decisions(
    decisions: object,
) -> tuple[DecisionRecord, ...]:
    """Convert ModelSampler decisions to a decision trace used by predicate evaluation."""

    # Avoid importing ModelSampler types at module import time.
    try:
        iterable = tuple(decisions)  # type: ignore[arg-type]
    except TypeError as exc:  # pragma: no cover
        raise HyperpriorsPredicateError(
            "decisions must be an iterable of sampler decisions.",
            details={"type": type(decisions).__name__},
        ) from exc

    out: list[DecisionRecord] = []
    for item in iterable:
        method = getattr(item, "method", None)
        target = getattr(item, "target", None)
        # Backward compatibility: older sampler decisions used `context_key`.
        if target is None:
            target = getattr(item, "context_key", None)
        value = getattr(item, "value", None)
        n_options = getattr(item, "n_options", None)
        if not isinstance(method, str) or not isinstance(target, str):
            raise HyperpriorsPredicateError(
                "Sampler decision is missing required fields.",
                details={"decision_type": type(item).__name__},
            )
        out.append(
            DecisionRecord(
                method=method,
                target=target,
                value=value,
                n_options=n_options if isinstance(n_options, int) else None,
            )
        )
    return tuple(out)


def parse_predicate_ast(
    payload: object,
    *,
    limits: PredicateLimits | None = None,
) -> PredicateAst:
    """Parse and strictly validate a predicate AST payload into typed nodes."""

    lim = PredicateLimits() if limits is None else limits
    node, budget = _parse_node(payload, limits=lim, depth=1)
    if budget.nodes > lim.max_ast_nodes:
        raise HyperpriorsPredicateError(
            "Predicate AST exceeds max_ast_nodes budget.",
            details={"max_ast_nodes": lim.max_ast_nodes, "nodes": budget.nodes},
        )
    return node


@dataclass(frozen=True, slots=True)
class _Budget:
    nodes: int
    depth: int


def _req_target(payload: dict[str, object], *, limits: PredicateLimits) -> str:
    if "target" in payload:
        return _req_str(payload, "target", limits=limits)
    # Backward compatibility: (handle_id, context_key) identity; in tier1 v1 those were equal.
    if "context_key" in payload:
        return _req_str(payload, "context_key", limits=limits)
    return _req_str(payload, "handle_id", limits=limits)


def _parse_node(
    payload: object,
    *,
    limits: PredicateLimits,
    depth: int,
) -> tuple[PredicateAst, _Budget]:
    if depth > limits.max_ast_depth:
        raise HyperpriorsPredicateError(
            "Predicate AST exceeds max_ast_depth budget.",
            details={"max_ast_depth": limits.max_ast_depth, "depth": depth},
        )
    if not isinstance(payload, dict):
        raise HyperpriorsPredicateError(
            "Predicate AST node must be an object.",
            details={"got": type(payload).__name__},
        )
    op = payload.get("op")
    if not isinstance(op, str):
        raise HyperpriorsPredicateError("Predicate AST node missing string 'op'.")
    if len(op) > limits.max_string_len:
        raise HyperpriorsPredicateError(
            "Predicate op exceeds max_string_len.",
            details={"max_string_len": limits.max_string_len, "len": len(op)},
        )

    if op in {"and", "or"}:
        args = payload.get("args")
        if not isinstance(args, list):
            raise HyperpriorsPredicateError(
                "Predicate AST 'args' must be a list.",
                details={"op": op},
            )
        if len(args) == 0:
            raise HyperpriorsPredicateError(
                "Predicate AST 'args' must be non-empty.",
                details={"op": op},
            )
        if len(args) > limits.max_args_per_node:
            raise HyperpriorsPredicateError(
                "Predicate AST exceeds max_args_per_node budget.",
                details={
                    "max_args_per_node": limits.max_args_per_node,
                    "args": len(args),
                    "op": op,
                },
            )
        parsed: list[PredicateAst] = []
        nodes = 1
        max_depth = depth
        for arg in args:
            child, child_budget = _parse_node(arg, limits=limits, depth=depth + 1)
            parsed.append(child)
            nodes += child_budget.nodes
            max_depth = max(max_depth, child_budget.depth)
        if op == "and":
            return And(op="and", args=tuple(parsed)), _Budget(
                nodes=nodes, depth=max_depth
            )
        return Or(op="or", args=tuple(parsed)), _Budget(nodes=nodes, depth=max_depth)

    if op == "pipeline_has_algorithm":
        algorithm_fqcn = _req_str(payload, "algorithm_fqcn", limits=limits)
        return (
            PipelineHasAlgorithm(
                op="pipeline_has_algorithm", algorithm_fqcn=algorithm_fqcn
            ),
            _Budget(nodes=1, depth=depth),
        )

    if op == "choice_in":
        target = _req_target(payload, limits=limits)
        option_idx_raw = payload.get("option_idx")
        if not isinstance(option_idx_raw, list) or len(option_idx_raw) == 0:
            raise HyperpriorsPredicateError(
                "choice_in.option_idx must be a non-empty list of integers."
            )
        if len(option_idx_raw) > limits.max_set_size:
            raise HyperpriorsPredicateError(
                "choice_in.option_idx exceeds max_set_size budget.",
                details={
                    "max_set_size": limits.max_set_size,
                    "size": len(option_idx_raw),
                },
            )
        option_idx: list[int] = []
        seen: set[int] = set()
        for idx in option_idx_raw:
            if not isinstance(idx, int) or idx < 0:
                raise HyperpriorsPredicateError(
                    "choice_in.option_idx must contain integers >= 0."
                )
            if idx in seen:
                continue
            seen.add(idx)
            option_idx.append(int(idx))
        if len(option_idx) == 0:
            raise HyperpriorsPredicateError(
                "choice_in.option_idx must contain at least one unique element."
            )
        return (
            ChoiceIn(op="choice_in", target=target, option_idx=tuple(option_idx)),
            _Budget(nodes=1, depth=depth),
        )

    if op in {"value_lt", "value_gt"}:
        target = _req_target(payload, limits=limits)
        value = _req_float(payload, "value")
        if op == "value_lt":
            return (
                ValueLt(op="value_lt", target=target, value=value),
                _Budget(nodes=1, depth=depth),
            )
        return (
            ValueGt(op="value_gt", target=target, value=value),
            _Budget(nodes=1, depth=depth),
        )

    if op == "value_in_range":
        target = _req_target(payload, limits=limits)
        min_v = _req_float(payload, "min")
        max_v = _req_float(payload, "max")
        if min_v > max_v:
            raise HyperpriorsPredicateError(
                "value_in_range requires min <= max.",
                details={"min": min_v, "max": max_v},
            )
        return (
            ValueInRange(op="value_in_range", target=target, min=min_v, max=max_v),
            _Budget(nodes=1, depth=depth),
        )

    raise HyperpriorsPredicateError("Unknown predicate op.", details={"op": op})


def _req_str(payload: dict[str, object], key: str, *, limits: PredicateLimits) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise HyperpriorsPredicateError(
            "Predicate AST missing required string field.",
            details={"field": key},
        )
    if len(value) > limits.max_string_len:
        raise HyperpriorsPredicateError(
            "Predicate field exceeds max_string_len.",
            details={
                "field": key,
                "max_string_len": limits.max_string_len,
                "len": len(value),
            },
        )
    return value


def _req_float(payload: dict[str, object], key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)):
        raise HyperpriorsPredicateError(
            "Predicate AST missing required numeric field.",
            details={"field": key},
        )
    x = float(value)
    if math.isnan(x) or math.isinf(x):
        raise HyperpriorsPredicateError(
            "Predicate numeric field must be finite.",
            details={"field": key},
        )
    return x


def evaluate_predicate(
    ast: PredicateAst,
    *,
    decision_trace: tuple[DecisionRecord, ...],
    pipeline_json: dict[str, object] | None = None,
) -> bool:
    """Evaluate a predicate AST against an explicit decision trace and pipeline_json."""

    pjson = {} if pipeline_json is None else pipeline_json
    if isinstance(ast, And):
        return all(
            evaluate_predicate(a, decision_trace=decision_trace, pipeline_json=pjson)
            for a in ast.args
        )
    if isinstance(ast, Or):
        return any(
            evaluate_predicate(a, decision_trace=decision_trace, pipeline_json=pjson)
            for a in ast.args
        )
    if isinstance(ast, PipelineHasAlgorithm):
        algorithms = pjson.get("algorithms")
        if not isinstance(algorithms, list):
            return False
        target = ast.algorithm_fqcn
        for entry in algorithms:
            if not isinstance(entry, dict):
                continue
            module = entry.get("module")
            name = entry.get("name")
            if isinstance(module, str) and isinstance(name, str):
                if f"{module}.{name}" == target:
                    return True
        return False

    # Atomic trace predicates: match by exact target (opaque identity).
    record = _last_trace_record(decision_trace, target=ast.target)  # type: ignore[arg-type]
    if record is None:
        return False

    if isinstance(ast, ChoiceIn):
        if record.method != "categorical":
            return False
        try:
            idx = int(record.value)  # type: ignore[arg-type]
        except Exception:
            return False
        return idx in set(ast.option_idx)

    if isinstance(ast, ValueLt):
        if record.method not in {"discrete", "continuous"}:
            return False
        try:
            v = float(record.value)  # type: ignore[arg-type]
        except Exception:
            return False
        return v < ast.value

    if isinstance(ast, ValueGt):
        if record.method not in {"discrete", "continuous"}:
            return False
        try:
            v = float(record.value)  # type: ignore[arg-type]
        except Exception:
            return False
        return v > ast.value

    if isinstance(ast, ValueInRange):
        if record.method not in {"discrete", "continuous"}:
            return False
        try:
            v = float(record.value)  # type: ignore[arg-type]
        except Exception:
            return False
        return ast.min <= v <= ast.max

    raise AssertionError(f"Unhandled predicate node: {type(ast)}")


def _last_trace_record(
    decision_trace: tuple[DecisionRecord, ...], *, target: str
) -> DecisionRecord | None:
    for rec in reversed(decision_trace):
        if rec.target == target:
            return rec
    return None
