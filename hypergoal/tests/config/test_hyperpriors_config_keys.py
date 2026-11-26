"""Test that Hyperpriors config keys are accepted by resolve_config."""

from __future__ import annotations

import pytest

from hypergoal.config.resolver import resolve_config
from hypergoal.optimization.hyperpriors.config import (
    HyperpriorsRuntimeConfigError,
    resolve_hyperpriors_runtime_config,
)


def test_hyperpriors_config_keys_resolve_with_flag_overrides() -> None:
    """All new Hyperpriors keys must be accepted by resolve_config with flag_overrides."""

    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "single_chunk",
            "hyperpriors.backend": "heuristic",
            "hyperpriors.evidence_window_gens": 3,
            "hyperpriors.context.max_actions": 48,
            "hyperpriors.budgets.max_algorithm_actions": 5,
            "hyperpriors.budgets.max_parameter_actions": 11,
            "hyperpriors.budgets.max_focused_clusters": 3,
            "hyperpriors.budgets.max_rendered_parameters": 21,
            "hyperpriors.budgets.max_rendered_traces": 55,
            "hyperpriors.memory.enabled": False,
            "hyperpriors.memory.hyperprior_memory_size": 4,
            "hyperpriors.audit.enabled": False,
            "hyperpriors.audit.capture_llm_io": True,
        },
    )

    assert resolved.entries["hyperpriors.enabled"].value is True
    assert resolved.entries["hyperpriors.strategy"].value == "single_chunk"
    assert resolved.entries["hyperpriors.backend"].value == "heuristic"
    assert resolved.entries["hyperpriors.evidence_window_gens"].value == 3
    assert resolved.entries["hyperpriors.context.max_actions"].value == 48
    assert resolved.entries["hyperpriors.budgets.max_algorithm_actions"].value == 5
    assert resolved.entries["hyperpriors.budgets.max_parameter_actions"].value == 11
    assert resolved.entries["hyperpriors.budgets.max_focused_clusters"].value == 3
    assert resolved.entries["hyperpriors.budgets.max_rendered_parameters"].value == 21
    assert resolved.entries["hyperpriors.budgets.max_rendered_traces"].value == 55
    assert resolved.entries["hyperpriors.memory.enabled"].value is False
    assert resolved.entries["hyperpriors.memory.hyperprior_memory_size"].value == 4
    assert resolved.entries["hyperpriors.audit.enabled"].value is False
    assert resolved.entries["hyperpriors.audit.capture_llm_io"].value is True


def test_hyperpriors_config_keys_have_correct_defaults() -> None:
    """Default values for all new Hyperpriors keys must match the spec."""

    resolved = resolve_config(scope="all")

    assert resolved.entries["hyperpriors.enabled"].value is False
    assert resolved.entries["hyperpriors.strategy"].value == "single_chunk"
    assert resolved.entries["hyperpriors.backend"].value == "noop"
    assert resolved.entries["hyperpriors.evidence_window_gens"].value == 2
    assert resolved.entries["hyperpriors.audit.enabled"].value is True
    assert resolved.entries["hyperpriors.audit.capture_llm_io"].value is False
    assert resolved.entries["hyperpriors.audit.prompt_excerpt_chars"].value == 50000
    assert resolved.entries["hyperpriors.budgets.max_algorithm_actions"].value == 8
    assert resolved.entries["hyperpriors.budgets.max_parameter_actions"].value == 16
    assert resolved.entries["hyperpriors.budgets.max_focused_clusters"].value == 2
    assert resolved.entries["hyperpriors.budgets.max_rendered_parameters"].value == 32
    assert resolved.entries["hyperpriors.budgets.max_rendered_traces"].value == 64
    assert resolved.entries["hyperpriors.memory.enabled"].value is True
    assert resolved.entries["hyperpriors.memory.hyperprior_memory_size"].value == 5
    # Existing bounds keys remain.
    assert resolved.entries["hyperpriors.context.max_targets"].value == 64
    assert resolved.entries["hyperpriors.context.max_actions"].value == 32
    assert resolved.entries["llm.dataset_description"].value is None


def test_hyperpriors_runtime_config_accepts_large_prompt_excerpt_values() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.audit.prompt_excerpt_chars": 200000,
            "hyperpriors.context.max_actions": 48,
        },
    )

    config = resolve_hyperpriors_runtime_config(resolved=resolved)
    assert config.audit_prompt_excerpt_chars == 200000
    assert config.max_actions == 48


def test_hyperpriors_runtime_config_uses_fixed_internal_strength_contract() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.backend": "heuristic",
        },
    )

    config = resolve_hyperpriors_runtime_config(resolved=resolved)

    assert config.enabled is True
    assert config.backend == "heuristic"


def test_hyperpriors_runtime_config_accepts_hierarchical_with_new_budget_keys() -> None:
    resolved_hierarchical = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "hierarchical",
            "hyperpriors.backend": "llm",
            "hyperpriors.budgets.max_algorithm_actions": 6,
            "hyperpriors.budgets.max_parameter_actions": 12,
            "hyperpriors.budgets.max_focused_clusters": 2,
            "hyperpriors.budgets.max_rendered_parameters": 18,
            "hyperpriors.budgets.max_rendered_traces": 40,
            "hyperpriors.memory.enabled": True,
            "hyperpriors.memory.hyperprior_memory_size": 3,
        },
    )

    config = resolve_hyperpriors_runtime_config(resolved=resolved_hierarchical)
    assert config.strategy == "hierarchical"
    assert config.backend == "llm"
    assert config.max_algorithm_actions == 6
    assert config.max_parameter_actions == 12
    assert config.max_focused_clusters == 2
    assert config.max_rendered_parameters == 18
    assert config.max_rendered_traces == 40
    assert config.memory_enabled is True
    assert config.hyperprior_memory_size == 3


def test_hierarchical_runtime_config_rejects_legacy_shared_budget_keys() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "hierarchical",
            "hyperpriors.backend": "llm",
            "hyperpriors.context.max_targets": 10,
            "hyperpriors.context.max_actions": 12,
        },
    )

    with pytest.raises(
        HyperpriorsRuntimeConfigError, match="do not apply to strategy='hierarchical'"
    ):
        resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hierarchical_runtime_config_rejects_non_llm_backends() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "hierarchical",
            "hyperpriors.backend": "noop",
        },
    )

    with pytest.raises(HyperpriorsRuntimeConfigError, match="only backend='llm'"):
        resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hyperpriors_runtime_config_rejects_context_aware() -> None:
    resolved_removed = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "context_aware",
            "hyperpriors.backend": "noop",
        },
    )

    with pytest.raises(HyperpriorsRuntimeConfigError, match="context_aware"):
        resolve_hyperpriors_runtime_config(resolved=resolved_removed)


def test_hyperpriors_runtime_config_accepts_rules_backends() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.backend": "rules",
            "hyperpriors.rules_table_path": "tables/my_table.json",
        },
    )
    config = resolve_hyperpriors_runtime_config(resolved=resolved)
    assert config.backend == "rules"
    assert config.rules_table_path == "tables/my_table.json"
    assert config.strategy == "single_chunk"

    resolved_online = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.backend": "rules_online",
        },
    )
    config_online = resolve_hyperpriors_runtime_config(resolved=resolved_online)
    assert config_online.backend == "rules_online"
    assert config_online.rules_table_path is None


def test_hyperpriors_runtime_config_rules_requires_table_path() -> None:
    """backend='rules' without hyperpriors.rules_table_path fails explicitly."""

    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.backend": "rules",
        },
    )
    with pytest.raises(HyperpriorsRuntimeConfigError, match="rules_table_path"):
        resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hyperpriors_runtime_config_rejects_table_path_for_other_backends() -> None:
    """hyperpriors.rules_table_path is only valid with backend='rules'."""

    for backend in ("rules_online", "heuristic", "noop"):
        resolved = resolve_config(
            scope="all",
            flag_overrides={
                "hyperpriors.enabled": True,
                "hyperpriors.backend": backend,
                "hyperpriors.rules_table_path": "tables/my_table.json",
            },
        )
        with pytest.raises(
            HyperpriorsRuntimeConfigError, match="only valid with backend='rules'"
        ):
            resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hyperpriors_runtime_config_ablation_withhold_defaults_to_none() -> None:
    """Unset hyperpriors.ablation.withhold resolves to None (no ablation)."""

    resolved = resolve_config(scope="all")
    assert resolved.entries["hyperpriors.ablation.withhold"].value is None

    config = resolve_hyperpriors_runtime_config(resolved=resolved)
    assert config.ablation_withhold is None


def test_hyperpriors_runtime_config_accepts_valid_ablation_withhold_values() -> None:
    """Both supported withhold families resolve verbatim."""

    for value in ("algorithm-verdicts", "parameter-actions"):
        resolved = resolve_config(
            scope="all",
            flag_overrides={
                "hyperpriors.enabled": True,
                "hyperpriors.strategy": "hierarchical",
                "hyperpriors.backend": "llm",
                "hyperpriors.ablation.withhold": value,
            },
        )
        config = resolve_hyperpriors_runtime_config(resolved=resolved)
        assert config.ablation_withhold == value


def test_hyperpriors_runtime_config_rejects_unknown_ablation_withhold() -> None:
    """Unsupported withhold values fail explicitly, naming the supported set."""

    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.ablation.withhold": "both",
        },
    )
    with pytest.raises(
        HyperpriorsRuntimeConfigError,
        match=r"hyperpriors\.ablation\.withhold.*algorithm-verdicts.*parameter-actions",
    ):
        resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hyperpriors_runtime_config_rejects_hierarchical_rules() -> None:
    for backend in ("rules", "rules_online"):
        resolved = resolve_config(
            scope="all",
            flag_overrides={
                "hyperpriors.enabled": True,
                "hyperpriors.strategy": "hierarchical",
                "hyperpriors.backend": backend,
                "hyperpriors.rules_table_path": "tables/my_table.json",
            },
        )

        with pytest.raises(HyperpriorsRuntimeConfigError):
            resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hierarchical_runtime_config_rejects_memory_without_audit() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "hierarchical",
            "hyperpriors.backend": "llm",
            "hyperpriors.memory.enabled": True,
            "hyperpriors.audit.enabled": False,
        },
    )

    with pytest.raises(
        HyperpriorsRuntimeConfigError, match="requires hyperpriors.audit.enabled"
    ):
        resolve_hyperpriors_runtime_config(resolved=resolved)


def test_hierarchical_runtime_config_accepts_audit_off_without_memory() -> None:
    resolved = resolve_config(
        scope="all",
        flag_overrides={
            "hyperpriors.enabled": True,
            "hyperpriors.strategy": "hierarchical",
            "hyperpriors.backend": "llm",
            "hyperpriors.memory.enabled": False,
            "hyperpriors.audit.enabled": False,
        },
    )

    config = resolve_hyperpriors_runtime_config(resolved=resolved)
    assert config.memory_enabled is False
    assert config.audit_enabled is False
