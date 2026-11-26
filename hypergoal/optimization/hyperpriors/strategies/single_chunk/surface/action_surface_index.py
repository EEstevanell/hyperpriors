"""Tier 1 ActionSurfaceIndex builder (handle-only identities).

This is orchestration support: it builds the audit artifact payload used for LLM context and
binding/validation. It does not implement Actions DSL semantics.

Note:
    Tier 1 targets have no hierarchical `context_key`; each is keyed
    by a single `target` string (for example CFG symbols like `Algorithm_param` and structure
    targets like `__ALGORITHM_GLOBAL__` for global algorithm preference decisions.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.grammar.cfg import Distribution, OneOf, Production, generate_cfg
from hypergoal.core.grammar.prefix_graph import (
    EndNode,
    PrefixGraph,
    PrefixNode,
    StartNode,
)
from hypergoal.core.registry import (
    PIPE_SENTINEL_END,
    PIPE_SENTINEL_START,
    get_algorithms,
)
from hypergoal.core.registry.search_registry_manifest import (
    SearchRegistryManifest,
    build_search_registry_manifest_from_graph,
)

_GLOBAL_ALGORITHM_TARGET = "__ALGORITHM_GLOBAL__"
_FORBIDDEN_ALGORITHM_GLOBAL_LABELS = frozenset({PIPE_SENTINEL_START, PIPE_SENTINEL_END})


@dataclass(frozen=True, slots=True)
class Tier1Budgets:
    max_actions: int = 32
    strength_levels: tuple[str, str, str] = ("weak", "moderate", "strong")
    max_constraints: int = 2
    max_resample_retries: int = 3


def build_tier1_action_surface_index_payload(
    *,
    graph: PrefixGraph,
    run_id: str,
    generation: int,
    strategy: str = "single_chunk",
    budgets: Tier1Budgets = Tier1Budgets(),
    max_targets: int = 64,
    min_options_per_target: int = 2,
    max_options_per_target: int | None = None,
    search_registry_manifest: SearchRegistryManifest | None = None,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Build a schema-valid Tier 1 ActionSurfaceIndex payload.

    Tier 1 contract:
        - categorical targets include CFG parameter handles and structure handles,
        - single chunk_id == "tier1.global".
    """

    if not run_id:
        raise ValueError("run_id must not be empty.")
    if generation < 0:
        raise ValueError("generation must be >= 0.")
    if max_targets < 1:
        raise ValueError("max_targets must be >= 1.")
    if min_options_per_target < 1:
        raise ValueError("min_options_per_target must be >= 1.")
    if (
        max_options_per_target is not None
        and max_options_per_target < min_options_per_target
    ):
        raise ValueError("max_options_per_target must be >= min_options_per_target.")

    cfg_targets = _extract_cfg_targets(
        graph,
        chunk_id="tier1.global",
    )
    if search_registry_manifest is None:
        global_algorithm_targets = _extract_global_algorithm_targets(
            graph,
            chunk_id="tier1.global",
        )
    else:
        global_algorithm_targets = _extract_global_algorithm_targets(
            graph,
            chunk_id="tier1.global",
            search_registry_manifest=search_registry_manifest,
        )
    all_targets = _merge_targets_or_raise(cfg_targets, global_algorithm_targets)
    require_global_algorithm_target = len(global_algorithm_targets) > 0
    if require_global_algorithm_target and not any(
        str(item.get("kind")) == "categorical"
        and str(item.get("target")) == _GLOBAL_ALGORITHM_TARGET
        for item in all_targets
    ):
        raise ValueError(
            "Single-Chunk action surface is missing the required global algorithm "
            f"target={_GLOBAL_ALGORITHM_TARGET!r}."
        )

    # Deterministic shortlist (Tier 1 bounded context).
    #
    # We prefer actionable categorical targets with small option catalogs so the prompt stays
    # within context budgets. Targets with n_options=1 are not actionable (bias has no effect).
    def is_categorical(t: dict[str, object]) -> bool:
        return str(t.get("kind")) == "categorical"

    global_target_candidate = next(
        (
            t
            for t in all_targets
            if is_categorical(t) and str(t.get("target")) == _GLOBAL_ALGORITHM_TARGET
        ),
        None,
    )

    non_global_cat = [
        t
        for t in all_targets
        if is_categorical(t) and str(t.get("target")) != _GLOBAL_ALGORITHM_TARGET
    ]

    if max_options_per_target is None:
        cat_candidates = [
            t for t in non_global_cat if int(t.get("n_options", 0)) >= min_options_per_target
        ]
    else:
        cat_candidates = [
            t
            for t in non_global_cat
            if int(t.get("n_options", 0)) >= min_options_per_target
            and int(t.get("n_options", 0)) <= max_options_per_target
        ]
    if not cat_candidates:
        cat_candidates = [
            t
            for t in non_global_cat
            if int(t.get("n_options", 0)) >= min_options_per_target
        ]
    if not cat_candidates:
        cat_candidates = list(non_global_cat)

    if isinstance(global_target_candidate, dict):
        cat_candidates = [global_target_candidate, *cat_candidates]

    non_cat = [t for t in all_targets if not is_categorical(t)]

    # Preserve categorical-first ranking before truncation so low max_targets values do not
    # collapse the surface to non-categorical targets when actionable categorical targets exist.
    sorted_cat = sorted(
        cat_candidates,
        key=lambda t: (
            0 if str(t.get("target")) == _GLOBAL_ALGORITHM_TARGET else 1,
            int(t.get("n_options", 0)),
            str(t.get("target", "")),
        ),
    )
    sorted_non_cat = sorted(
        non_cat,
        key=lambda t: (
            str(t.get("kind", "")),
            str(t.get("target", "")),
        ),
    )
    shortlisted = [*sorted_cat, *sorted_non_cat]
    shortlisted = shortlisted[:max_targets]

    if not any(
        str(item.get("target")) == _GLOBAL_ALGORITHM_TARGET for item in shortlisted
    ):
        global_target = next(
            (
                item
                for item in sorted_cat
                if str(item.get("target")) == _GLOBAL_ALGORITHM_TARGET
            ),
            None,
        )
        if isinstance(global_target, dict):
            if len(shortlisted) >= max_targets:
                shortlisted = [global_target, *shortlisted[:-1]]
            else:
                shortlisted = [global_target, *shortlisted]

    return {
        "schema_version": "hyperpriors.action_surface_index",
        "run_id": run_id,
        "generation": int(generation),
        "created_at_utc": _timestamp_now(created_at_utc),
        "strategy": str(strategy),
        "chunks": [
            {
                "chunk_id": "tier1.global",
                "label": "Single-Chunk strategy",
                "token_budget_hint": 0,
                "complexity_weight": 1.0,
            }
        ],
        "targets": shortlisted,
        "budgets": {
            "max_actions": int(budgets.max_actions),
            "strength_levels": list(budgets.strength_levels),
            "max_constraints": int(budgets.max_constraints),
            "max_resample_retries": int(budgets.max_resample_retries),
        },
    }


def iter_graph_cfg_productions(graph: PrefixGraph) -> Iterator[Production]:
    """Yield the CFG productions of every algorithm of ``graph``, in a stable order.

    Each algorithm's CFG is resolved against the graph's algorithms and the global
    registry. These are the productions the action surface's targets come from.
    """

    graph_algorithms: set[type[Algorithm]] = {
        node.last_algorithm for node in graph.nodes() if isinstance(node, PrefixNode)
    }
    global_registry = {cls for cls in get_algorithms()}
    cfg_registry = sorted(
        graph_algorithms | global_registry,
        key=lambda cls: (cls.__module__, cls.__qualname__, cls.__name__),
    )
    for alg in sorted(
        graph_algorithms,
        key=lambda cls: (cls.__module__, cls.__qualname__, cls.__name__),
    ):
        grammar = generate_cfg(alg, registry=cfg_registry)
        yield from grammar.productions_by_name().values()


def _extract_cfg_targets(
    graph: PrefixGraph,
    *,
    chunk_id: str,
) -> list[dict[str, object]]:
    """Extract handle-only targets from CFGs induced by the graph's algorithms."""

    seen: dict[tuple[str, str], dict[str, object]] = {}

    for prod in iter_graph_cfg_productions(graph):
        if isinstance(prod, OneOf):
            entry = _categorical_target(
                chunk_id=chunk_id,
                target=str(prod.head.name),
                options=tuple(sym.name for sym in prod.options),
            )
            key = ("categorical", str(entry["target"]))
            _dedupe_or_raise(seen, key=key, entry=entry)
        elif isinstance(prod, Distribution):
            if prod.name == "categorical":
                raw_options = prod.parameters.get("options", [])
                if not isinstance(raw_options, list) or not raw_options:
                    continue
                entry = _categorical_target(
                    chunk_id=chunk_id,
                    target=str(prod.head.name),
                    options=tuple(str(o) for o in raw_options),
                )
                key = ("categorical", str(entry["target"]))
                _dedupe_or_raise(seen, key=key, entry=entry)
            elif prod.name in {"discrete", "continuous"}:
                bounds_entry = _numeric_target(
                    chunk_id=chunk_id,
                    target=str(prod.head.name),
                    min_v=float(prod.parameters.get("min", 0.0)),
                    max_v=float(prod.parameters.get("max", 0.0)),
                )
                key = ("numeric", str(bounds_entry["target"]))
                _dedupe_or_raise(seen, key=key, entry=bounds_entry)
            elif prod.name == "boolean":
                entry = _boolean_target(
                    chunk_id=chunk_id,
                    target=str(prod.head.name),
                )
                key = ("boolean", str(entry["target"]))
                _dedupe_or_raise(seen, key=key, entry=entry)
            # Unsupported distribution types are ignored in Tier 1.

    return [seen[k] for k in sorted(seen.keys())]


def _dedupe_or_raise(
    seen: dict[tuple[str, str], dict[str, object]],
    *,
    key: tuple[str, str],
    entry: dict[str, object],
) -> None:
    existing = seen.get(key)
    if existing is None:
        seen[key] = entry
        return
    if existing != entry:
        raise ValueError(
            "Conflicting action-surface target specs for the same (kind,target). "
            f"kind={key[0]!r}, target={key[1]!r}."
        )


def _merge_targets_or_raise(
    *target_groups: list[dict[str, object]],
) -> list[dict[str, object]]:
    seen: dict[tuple[str, str], dict[str, object]] = {}
    for group in target_groups:
        for entry in group:
            kind = entry.get("kind")
            target = entry.get("target")
            if not isinstance(kind, str) or not isinstance(target, str):
                continue
            _dedupe_or_raise(seen, key=(kind, target), entry=entry)
    return [seen[k] for k in sorted(seen.keys())]


def _extract_global_algorithm_targets(
    graph: PrefixGraph,
    *,
    chunk_id: str,
    search_registry_manifest: SearchRegistryManifest | None = None,
) -> list[dict[str, object]]:
    """Extract deterministic global algorithm target from active graph algorithms."""

    resolved_search_registry_manifest = (
        build_search_registry_manifest_from_graph(graph)
        if search_registry_manifest is None
        else search_registry_manifest
    )
    algorithms = tuple(
        sorted(
            (algorithm.cls for algorithm in resolved_search_registry_manifest.algorithms),
            key=lambda cls: (cls.__name__, cls.__module__, cls.__qualname__),
        )
    )
    options = tuple(alg.__name__ for alg in algorithms)
    if len(options) == 0:
        raise ValueError(
            "Single-Chunk action surface requires at least one active algorithm for "
            f"target={_GLOBAL_ALGORITHM_TARGET!r}."
        )
    if any(label in _FORBIDDEN_ALGORITHM_GLOBAL_LABELS for label in options):
        raise ValueError(
            "Global algorithm option catalog contains forbidden sentinel labels.",
        )
    return [
        _categorical_target(
            chunk_id=chunk_id,
            target=_GLOBAL_ALGORITHM_TARGET,
            options=options,
            target_family="algorithm_global",
            catalog_ordering="prefix_graph.algorithms.global_weight_plane.v1",
            ordering_notes=(
                "Deterministic active-generation algorithm catalog for global "
                "node-weight preferences."
            ),
        )
    ]


def _active_generation_algorithms(graph: PrefixGraph) -> tuple[type[Algorithm], ...]:
    active_algorithms: set[type[Algorithm]] = {
        node.last_algorithm for node in graph.nodes() if isinstance(node, PrefixNode)
    }
    sorted_algorithms = sorted(
        active_algorithms,
        key=lambda cls: (cls.__name__, cls.__module__, cls.__qualname__),
    )
    labels = [algorithm.__name__ for algorithm in sorted_algorithms]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(
            "Active generation contains duplicate algorithm names that cannot be "
            "represented in the global algorithm target catalog. "
            f"duplicate_names={duplicates!r}."
        )
    return tuple(sorted_algorithms)


def _extract_structure_targets(
    graph: PrefixGraph,
    *,
    chunk_id: str,
) -> list[dict[str, object]]:
    """Extract categorical structure targets from active prefix-graph catalogs."""

    union_catalogs: dict[str, set[str]] = {}
    for node in sorted(graph.nodes(), key=_structure_node_sort_key):
        prev_alg_name: str
        if isinstance(node, StartNode):
            prev_alg_name = PIPE_SENTINEL_START
        elif isinstance(node, PrefixNode):
            prev_alg_name = node.last_algorithm.__name__
        else:
            # End nodes do not emit outgoing structure targets.
            continue

        options = _structure_option_catalog(
            prev_alg_name=prev_alg_name, successors=graph.successors(node)
        )
        if len(options) == 0:
            continue

        target = prev_alg_name
        if target not in union_catalogs:
            union_catalogs[target] = set()
        union_catalogs[target].update(options)

    out: list[dict[str, object]] = []
    for target in sorted(union_catalogs):
        merged_options = tuple(
            sorted(union_catalogs[target], key=_structure_option_sort_key)
        )
        out.append(
            _categorical_target(
                chunk_id=chunk_id,
                target=target,
                options=merged_options,
                target_family="algorithm_edge",
                catalog_ordering="prefix_graph.successors.algorithm_name_union.v0",
                ordering_notes=(
                    "Deterministic union of prefix-graph successor algorithm-name "
                    "catalogs for this structure target with __END__ last."
                ),
            )
        )
    return out


def _structure_option_catalog(
    *,
    prev_alg_name: str,
    successors: tuple[object, ...],
) -> tuple[str, ...]:
    names: list[str] = []
    for successor in successors:
        if isinstance(successor, PrefixNode):
            names.append(successor.last_algorithm.__name__)
        elif isinstance(successor, EndNode):
            names.append(PIPE_SENTINEL_END)
        elif isinstance(successor, StartNode):
            raise ValueError(
                "Invalid prefix graph: StartNode cannot appear as a successor in a "
                "structure catalog.",
            )
        else:
            raise ValueError(
                "Invalid prefix graph successor type in structure catalog. "
                f"prev={prev_alg_name!r}, successor_type={type(successor)!r}.",
            )

    dupes = sorted({name for name in names if names.count(name) > 1})
    if len(dupes) > 0:
        raise ValueError(
            "Prefix-graph successor catalog contains duplicate algorithm identities "
            f"for one structure target target={prev_alg_name!r}, duplicates={dupes!r}."
        )

    return tuple(sorted(names, key=_structure_option_sort_key))


def _structure_option_sort_key(name: str) -> tuple[int, str]:
    return (1, "") if name == PIPE_SENTINEL_END else (0, name)


def _structure_node_sort_key(node: object) -> tuple[int, str, tuple[str, ...]]:
    if isinstance(node, StartNode):
        return (0, "", ())
    if isinstance(node, PrefixNode):
        return (
            1,
            ".".join(
                (
                    node.last_algorithm.__module__,
                    node.last_algorithm.__qualname__,
                    node.last_algorithm.__name__,
                )
            ),
            tuple(sorted(repr(t) for t in node.available_types)),
        )
    return (2, "", ())


def _categorical_target(
    *,
    chunk_id: str,
    target: str,
    options: tuple[str, ...],
    target_family: str = "parameter",
    catalog_ordering: str = "cfg.oneof.options_order.v0",
    ordering_notes: str = "Matches core CFG OneOf.options order for this symbol.",
) -> dict[str, object]:
    if target_family not in {"parameter", "algorithm_global", "algorithm_edge"}:
        raise ValueError(
            "target_family must be one of: parameter, algorithm_global, algorithm_edge. "
            f"Got {target_family!r} for target={target!r}."
        )
    option_catalog = [
        {"option_idx": int(i), "label": str(label)} for i, label in enumerate(options)
    ]
    return {
        "chunk_id": chunk_id,
        "target": target,
        "target_family": target_family,
        "kind": "categorical",
        "n_options": int(len(option_catalog)),
        "option_catalog": option_catalog,
        "ordering": {
            "catalog_ordering": catalog_ordering,
            "notes": ordering_notes,
        },
        "bounds": {},
    }


def _numeric_target(
    *,
    chunk_id: str,
    target: str,
    min_v: float,
    max_v: float,
) -> dict[str, object]:
    if min_v > max_v:
        min_v, max_v = max_v, min_v
    span = float(max_v) - float(min_v)
    dev_max = max(1e-6, span)
    return {
        "chunk_id": chunk_id,
        "target": target,
        "kind": "numeric",
        "bounds": {
            "mean_min": float(min_v),
            "mean_max": float(max_v),
            "dev_min": 0.0,
            "dev_max": float(dev_max),
            "clamp_min": float(min_v),
            "clamp_max": float(max_v),
        },
    }


def _boolean_target(*, chunk_id: str, target: str) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "target": target,
        "kind": "boolean",
        "bounds": {
            "p_true_min": 0.0,
            "p_true_max": 1.0,
        },
    }


def _timestamp_now(maybe_timestamp: str | None) -> str:
    if isinstance(maybe_timestamp, str) and maybe_timestamp.strip():
        return maybe_timestamp
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
