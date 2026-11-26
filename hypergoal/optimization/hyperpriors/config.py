"""Typed runtime config for Hyperpriors operator wiring."""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.config.resolver import ResolvedConfig

_VALID_STRATEGIES = {"single_chunk", "hierarchical"}
_VALID_BACKENDS = {"noop", "heuristic", "llm", "rules", "rules_online"}
_VALID_ABLATION_WITHHOLD = {"algorithm-verdicts", "parameter-actions"}


class HyperpriorsRuntimeConfigError(RuntimeError):
    """Raised when Hyperpriors runtime config is invalid or incomplete."""

    def __init__(self, message: str, *, details: dict[str, object] | None = None):
        super().__init__(message)
        self.details: dict[str, object] = details or {}


class HierarchicalUnsupportedBackendError(HyperpriorsRuntimeConfigError):
    """Raised when hierarchical hyperpriors is asked to use an unsupported backend."""


@dataclass(frozen=True, slots=True)
class HyperpriorsConfig:
    """Resolved operator configuration for Hyperpriors runtime."""

    enabled: bool = False
    strategy: str = "single_chunk"
    backend: str = "noop"
    rules_table_path: str | None = None
    ablation_withhold: str | None = None
    evidence_window_gens: int = 2
    max_targets: int = 64
    max_actions: int = 32
    max_algorithm_actions: int = 8
    max_parameter_actions: int = 16
    max_focused_clusters: int = 2
    max_rendered_parameters: int = 32
    max_rendered_traces: int = 64
    memory_enabled: bool = True
    hyperprior_memory_size: int = 5
    audit_enabled: bool = True
    audit_capture_llm_io: bool = False
    audit_prompt_excerpt_chars: int = 50000
    audit_capture_llm_prompt_text: bool = False
    audit_capture_model_probabilities_raw: bool = False


def resolve_hyperpriors_runtime_config(
    *, resolved: ResolvedConfig
) -> HyperpriorsConfig:
    """Map a ResolvedConfig into a typed HyperpriorsConfig with explicit validation."""

    enabled = _required_bool(resolved, "hyperpriors.enabled")
    strategy = _required_string(resolved, "hyperpriors.strategy")
    backend = _required_string(resolved, "hyperpriors.backend")
    rules_table_path = _optional_string(resolved, "hyperpriors.rules_table_path")
    ablation_withhold = _optional_string(resolved, "hyperpriors.ablation.withhold")
    evidence_window_gens = _required_int(resolved, "hyperpriors.evidence_window_gens")
    max_targets = _required_int(resolved, "hyperpriors.context.max_targets")
    max_actions = _required_int(resolved, "hyperpriors.context.max_actions")
    max_algorithm_actions = _required_int(
        resolved, "hyperpriors.budgets.max_algorithm_actions"
    )
    max_parameter_actions = _required_int(
        resolved, "hyperpriors.budgets.max_parameter_actions"
    )
    max_focused_clusters = _required_int(
        resolved, "hyperpriors.budgets.max_focused_clusters"
    )
    max_rendered_parameters = _required_int(
        resolved, "hyperpriors.budgets.max_rendered_parameters"
    )
    max_rendered_traces = _required_int(
        resolved, "hyperpriors.budgets.max_rendered_traces"
    )
    memory_enabled = _required_bool(resolved, "hyperpriors.memory.enabled")
    hyperprior_memory_size = _required_int(
        resolved, "hyperpriors.memory.hyperprior_memory_size"
    )
    audit_enabled = _required_bool(resolved, "hyperpriors.audit.enabled")
    audit_capture_llm_io = _required_bool(resolved, "hyperpriors.audit.capture_llm_io")
    audit_prompt_excerpt_chars = _required_int(
        resolved, "hyperpriors.audit.prompt_excerpt_chars"
    )
    audit_capture_llm_prompt_text = _required_bool(
        resolved, "hyperpriors.audit.capture_llm_prompt_text"
    )
    audit_capture_model_probabilities_raw = _required_bool(
        resolved, "hyperpriors.audit.capture_model_probabilities_raw"
    )

    if strategy not in _VALID_STRATEGIES:
        raise HyperpriorsRuntimeConfigError(
            f"Unknown hyperpriors.strategy: {strategy!r}. "
            f"Supported values: {sorted(_VALID_STRATEGIES)}.",
            details={"strategy": strategy, "supported": sorted(_VALID_STRATEGIES)},
        )
    if backend not in _VALID_BACKENDS:
        raise HyperpriorsRuntimeConfigError(
            f"Unknown hyperpriors.backend: {backend!r}. "
            f"Supported values: {sorted(_VALID_BACKENDS)}.",
            details={"backend": backend, "supported": sorted(_VALID_BACKENDS)},
        )
    if strategy == "hierarchical" and backend != "llm":
        raise HierarchicalUnsupportedBackendError(
            "Hierarchical Hyperpriors supports only backend='llm' "
            f"(got {backend!r}).",
            details={"strategy": strategy, "backend": backend, "supported": ["llm"]},
        )
    if strategy == "hierarchical" and memory_enabled and not audit_enabled:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.memory.enabled=true requires hyperpriors.audit.enabled=true "
            "for strategy='hierarchical': continuity memory is read back from the "
            "audit artifacts. Enable audit or set hyperpriors.memory.enabled=false.",
            details={
                "strategy": strategy,
                "memory_enabled": memory_enabled,
                "audit_enabled": audit_enabled,
            },
        )
    if (
        ablation_withhold is not None
        and ablation_withhold not in _VALID_ABLATION_WITHHOLD
    ):
        raise HyperpriorsRuntimeConfigError(
            f"Unknown hyperpriors.ablation.withhold: {ablation_withhold!r}. "
            f"Supported values: {sorted(_VALID_ABLATION_WITHHOLD)} (or unset).",
            details={
                "ablation_withhold": ablation_withhold,
                "supported": sorted(_VALID_ABLATION_WITHHOLD),
            },
        )
    if backend == "rules" and rules_table_path is None:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.rules_table_path is required for backend='rules': the "
            "backend ships no table data, so the experiment must supply the "
            "static table it distilled (see "
            "hypergoal/examples/experiments/assets/negative_guidance/"
            "rules_static_components.json).",
            details={"backend": backend, "rules_table_path": None},
        )
    if backend != "rules" and rules_table_path is not None:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.rules_table_path is only valid with backend='rules' "
            f"(got backend={backend!r}); rules_online runs without a static "
            "table by design.",
            details={"backend": backend, "rules_table_path": rules_table_path},
        )
    if evidence_window_gens < 1:
        raise HyperpriorsRuntimeConfigError(
            f"hyperpriors.evidence_window_gens must be >= 1 (got {evidence_window_gens}).",
            details={"evidence_window_gens": evidence_window_gens},
        )
    if max_targets < 1:
        raise HyperpriorsRuntimeConfigError(
            f"hyperpriors.context.max_targets must be >= 1 (got {max_targets}).",
            details={"max_targets": max_targets},
        )
    if max_actions < 1:
        raise HyperpriorsRuntimeConfigError(
            f"hyperpriors.context.max_actions must be >= 1 (got {max_actions}).",
            details={"max_actions": max_actions},
        )
    if max_algorithm_actions < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.budgets.max_algorithm_actions must be >= 1 "
            f"(got {max_algorithm_actions}).",
            details={"max_algorithm_actions": max_algorithm_actions},
        )
    if max_parameter_actions < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.budgets.max_parameter_actions must be >= 1 "
            f"(got {max_parameter_actions}).",
            details={"max_parameter_actions": max_parameter_actions},
        )
    if max_focused_clusters < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.budgets.max_focused_clusters must be >= 1 "
            f"(got {max_focused_clusters}).",
            details={"max_focused_clusters": max_focused_clusters},
        )
    if max_rendered_parameters < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.budgets.max_rendered_parameters must be >= 1 "
            f"(got {max_rendered_parameters}).",
            details={"max_rendered_parameters": max_rendered_parameters},
        )
    if max_rendered_traces < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.budgets.max_rendered_traces must be >= 1 "
            f"(got {max_rendered_traces}).",
            details={"max_rendered_traces": max_rendered_traces},
        )
    if hyperprior_memory_size < 1:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.memory.hyperprior_memory_size must be >= 1 "
            f"(got {hyperprior_memory_size}).",
            details={"hyperprior_memory_size": hyperprior_memory_size},
        )
    if audit_prompt_excerpt_chars < 0:
        raise HyperpriorsRuntimeConfigError(
            "hyperpriors.audit.prompt_excerpt_chars must be >= 0 "
            f"(got {audit_prompt_excerpt_chars}).",
            details={"audit_prompt_excerpt_chars": audit_prompt_excerpt_chars},
        )
    _validate_hierarchical_budget_keys(
        resolved=resolved,
        strategy=strategy,
    )

    return HyperpriorsConfig(
        enabled=enabled,
        strategy=strategy,
        backend=backend,
        rules_table_path=rules_table_path,
        ablation_withhold=ablation_withhold,
        evidence_window_gens=evidence_window_gens,
        max_targets=max_targets,
        max_actions=max_actions,
        max_algorithm_actions=max_algorithm_actions,
        max_parameter_actions=max_parameter_actions,
        max_focused_clusters=max_focused_clusters,
        max_rendered_parameters=max_rendered_parameters,
        max_rendered_traces=max_rendered_traces,
        memory_enabled=memory_enabled,
        hyperprior_memory_size=hyperprior_memory_size,
        audit_enabled=audit_enabled,
        audit_capture_llm_io=audit_capture_llm_io,
        audit_prompt_excerpt_chars=audit_prompt_excerpt_chars,
        audit_capture_llm_prompt_text=audit_capture_llm_prompt_text,
        audit_capture_model_probabilities_raw=audit_capture_model_probabilities_raw,
    )


def _required_bool(resolved: ResolvedConfig, key: str) -> bool:
    value = resolved.entries[key].value
    if isinstance(value, bool):
        return value
    raise HyperpriorsRuntimeConfigError(
        f"Expected bool for {key!r} (got {type(value).__name__}).",
        details={"key": key, "value": value},
    )


def _optional_string(resolved: ResolvedConfig, key: str) -> str | None:
    value = resolved.entries[key].value
    if value is None:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise HyperpriorsRuntimeConfigError(
        f"Expected non-empty string or unset for {key!r} (got {value!r}).",
        details={"key": key, "value": value},
    )


def _required_string(resolved: ResolvedConfig, key: str) -> str:
    value = resolved.entries[key].value
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise HyperpriorsRuntimeConfigError(
        f"Expected non-empty string for {key!r} (got {value!r}).",
        details={"key": key, "value": value},
    )


def _required_int(resolved: ResolvedConfig, key: str) -> int:
    value = resolved.entries[key].value
    if isinstance(value, bool):
        raise HyperpriorsRuntimeConfigError(
            f"Expected int for {key!r} (got bool).",
            details={"key": key, "value": value},
        )
    if isinstance(value, int):
        return value
    raise HyperpriorsRuntimeConfigError(
        f"Expected int for {key!r} (got {type(value).__name__}).",
        details={"key": key, "value": value},
    )


def _required_float(resolved: ResolvedConfig, key: str) -> float:
    value = resolved.entries[key].value
    if isinstance(value, bool):
        raise HyperpriorsRuntimeConfigError(
            f"Expected float for {key!r} (got bool).",
            details={"key": key, "value": value},
        )
    if isinstance(value, (int, float)):
        return float(value)
    raise HyperpriorsRuntimeConfigError(
        f"Expected float for {key!r} (got {type(value).__name__}).",
        details={"key": key, "value": value},
    )


def _validate_hierarchical_budget_keys(
    *,
    resolved: ResolvedConfig,
    strategy: str,
) -> None:
    if strategy != "hierarchical":
        return
    legacy_budget_keys = (
        "hyperpriors.context.max_targets",
        "hyperpriors.context.max_actions",
    )
    conflicting_keys = [
        key for key in legacy_budget_keys if resolved.entries[key].origin != "default"
    ]
    if not conflicting_keys:
        return
    raise HyperpriorsRuntimeConfigError(
        "hyperpriors.context.max_targets and hyperpriors.context.max_actions do not "
        "apply to strategy='hierarchical'; use "
        "hyperpriors.budgets.max_algorithm_actions, "
        "hyperpriors.budgets.max_parameter_actions, "
        "hyperpriors.budgets.max_focused_clusters, and "
        "hyperpriors.budgets.max_rendered_parameters instead.",
        details={
            "strategy": strategy,
            "conflicting_keys": conflicting_keys,
        },
    )
