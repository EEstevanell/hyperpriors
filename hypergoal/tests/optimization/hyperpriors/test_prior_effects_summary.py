"""Tests for render_prior_realized_effects helper."""

from __future__ import annotations

import json
from pathlib import Path

from hypergoal.optimization.hyperpriors.context.prior_effects_summary import (
    render_prior_realized_effects,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _summary_payload(
    *, generation: int, touched_targets: int, empty_plan: bool
) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.effective_policy_summary",
        "run_id": "test-run",
        "generation": generation,
        "created_at_utc": "2026-01-01T00:00:00Z",
        "strategy": "single_chunk",
        "touched_targets": touched_targets,
        "empty_normalized_plan": empty_plan,
        "effective_sampling_enabled": True,
        "strength_counts": {"weak": 0, "moderate": touched_targets, "strong": 0},
        "mean_effect_shift": 1.5,
        "max_effect_shift": 3.0,
    }


def _effects_payload(
    *, generation: int, effects: list[dict[str, object]]
) -> dict[str, object]:
    return {
        "schema_version": "hyperpriors.effective_policy_effects",
        "run_id": "test-run",
        "generation": generation,
        "created_at_utc": "2026-01-01T00:00:00Z",
        "strategy": "single_chunk",
        "touched_targets": len(effects),
        "effects": effects,
    }


def test_render_prior_realized_effects_returns_fallback_at_gen0(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    result = render_prior_realized_effects(gen_dir, generation=0)
    assert "No prior generation" in result


def test_render_prior_realized_effects_returns_fallback_when_no_file(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    gen_dir.mkdir(parents=True)
    result = render_prior_realized_effects(gen_dir, generation=1)
    assert "No prior generation" in result


def test_render_prior_realized_effects_returns_fallback_when_gen_dir_is_none() -> None:
    result = render_prior_realized_effects(None, generation=5)
    assert "No prior generation" in result


def test_render_prior_realized_effects_renders_categorical_effect(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=0, touched_targets=1, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(
            generation=0,
            effects=[
                {
                    "chunk_id": "tier1.global",
                    "target": "LogisticRegression_penalty",
                    "effect_kind": "categorical_odds_shift",
                    "requested_strength": "moderate",
                    "confidence": 0.75,
                    "rationale": "l2 dominates positive evidence.",
                    "option_idx": 1,
                    "option_label": "l2",
                    "base_probability": 0.33,
                    "effective_probability": 0.60,
                    "base_summary": None,
                    "effective_summary": None,
                    "odds_ratio_shift": 3.0,
                    "equivalent_effect_shift": 0.27,
                    "minimum_effect_target": 3.0,
                    "minimum_effect_achieved": True,
                    "option_rank_before": 1,
                    "option_rank_after": 0,
                }
            ],
        ),
    )

    result = render_prior_realized_effects(gen_dir, generation=1)

    assert "LogisticRegression_penalty" in result
    assert "l2" in result
    assert "categorical odds shift" in result
    assert "×3.00" in result
    assert "effect realized" in result


def test_render_prior_realized_effects_renders_numeric_boolean_and_clamp_effects(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0002"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=1, touched_targets=3, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(
            generation=1,
            effects=[
                {
                    "chunk_id": "tier1.global",
                    "target": "LogisticRegression_C",
                    "effect_kind": "numeric_prior_shift",
                    "requested_strength": "strong",
                    "confidence": 0.82,
                    "rationale": "Regularization cluster is stable.",
                    "option_idx": None,
                    "option_label": None,
                    "base_probability": None,
                    "effective_probability": None,
                    "base_summary": {"mean": 1.0, "dev": 0.5},
                    "effective_summary": {"mean": 2.0, "dev": 0.2},
                    "odds_ratio_shift": None,
                    "equivalent_effect_shift": 1.0,
                    "minimum_effect_target": 2.0,
                    "minimum_effect_achieved": True,
                    "option_rank_before": None,
                    "option_rank_after": None,
                },
                {
                    "chunk_id": "tier1.global",
                    "target": "LogisticRegression_fit_intercept",
                    "effect_kind": "boolean_prior_shift",
                    "requested_strength": "weak",
                    "confidence": 0.63,
                    "rationale": "Intercept usually helps.",
                    "option_idx": None,
                    "option_label": None,
                    "base_probability": 0.5,
                    "effective_probability": 0.8,
                    "base_summary": {"p_true": 0.5},
                    "effective_summary": {"p_true": 0.8},
                    "odds_ratio_shift": 4.0,
                    "equivalent_effect_shift": 0.3,
                    "minimum_effect_target": 0.5,
                    "minimum_effect_achieved": True,
                    "option_rank_before": None,
                    "option_rank_after": None,
                },
                {
                    "chunk_id": "tier1.global",
                    "target": "SVC_C",
                    "effect_kind": "numeric_clamp",
                    "requested_strength": None,
                    "confidence": 0.9,
                    "rationale": "Remove unstable extremes.",
                    "option_idx": None,
                    "option_label": None,
                    "base_probability": None,
                    "effective_probability": None,
                    "base_summary": {"min": 0.01, "max": 100.0},
                    "effective_summary": {"min": 0.1, "max": 10.0},
                    "odds_ratio_shift": None,
                    "equivalent_effect_shift": 89.91,
                    "minimum_effect_target": None,
                    "minimum_effect_achieved": None,
                    "option_rank_before": None,
                    "option_rank_after": None,
                },
            ],
        ),
    )

    result = render_prior_realized_effects(gen_dir, generation=2)

    assert "LogisticRegression_C" in result
    assert "mean 1→2, dev 0.5→0.2" in result
    assert "LogisticRegression_fit_intercept" in result
    assert "p_true 0.5→0.8" in result
    assert "SVC_C" in result
    assert "[0.01, 100]→[0.1, 10]" in result
    assert "effect realized" in result
    assert "effect not applicable" in result


def test_render_prior_realized_effects_renders_numeric_diversify_effect(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0002"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=1, touched_targets=1, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(
            generation=1,
            effects=[
                {
                    "chunk_id": "tier1.global",
                    "target": "LogisticRegression_C",
                    "effect_kind": "numeric_diversify",
                    "requested_strength": "moderate",
                    "confidence": 0.77,
                    "rationale": "Flatten the collapsed interval for one generation.",
                    "option_idx": None,
                    "option_label": None,
                    "base_probability": None,
                    "effective_probability": None,
                    "base_summary": {"min": 0.9, "max": 1.1},
                    "effective_summary": {"min": 0.5, "max": 5.0},
                    "odds_ratio_shift": None,
                    "equivalent_effect_shift": 4.4,
                    "minimum_effect_target": None,
                    "minimum_effect_achieved": None,
                    "option_rank_before": None,
                    "option_rank_after": None,
                }
            ],
        ),
    )

    result = render_prior_realized_effects(gen_dir, generation=2)

    assert "LogisticRegression_C" in result
    assert "numeric diversify" in result
    assert "[0.9, 1.1]→[0.5, 5]" in result


def test_render_prior_realized_effects_renders_saturation_limited_label(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0002"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=1, touched_targets=1, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(
            generation=1,
            effects=[
                {
                    "chunk_id": "tier1.global",
                    "target": "SVC_kernel",
                    "effect_kind": "categorical_odds_shift",
                    "requested_strength": "strong",
                    "confidence": 0.51,
                    "rationale": "Kernel preference was constrained by existing mass.",
                    "option_idx": 2,
                    "option_label": "rbf",
                    "base_probability": 0.32,
                    "effective_probability": 0.41,
                    "base_summary": None,
                    "effective_summary": None,
                    "odds_ratio_shift": 1.48,
                    "equivalent_effect_shift": 0.09,
                    "minimum_effect_target": 6.0,
                    "minimum_effect_achieved": False,
                    "option_rank_before": 1,
                    "option_rank_after": 1,
                }
            ],
        ),
    )

    result = render_prior_realized_effects(gen_dir, generation=2)

    assert "SVC_kernel" in result
    assert "effect limited by base saturation" in result


def test_render_prior_realized_effects_supports_hierarchical_final_layout(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0003"
    prior_final_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0002" / "final"

    _write_json(
        prior_final_dir / "effective_policy_summary.json",
        _summary_payload(generation=2, touched_targets=1, empty_plan=False),
    )
    _write_json(
        prior_final_dir / "effective_policy_effects.json",
        _effects_payload(
            generation=2,
            effects=[
                {
                    "chunk_id": "tier1.global",
                    "target": "TfidfVectorizer_use_idf",
                    "effect_kind": "boolean_prior_shift",
                    "requested_strength": "moderate",
                    "confidence": 0.71,
                    "rationale": "Stable text pipelines use idf.",
                    "option_idx": None,
                    "option_label": None,
                    "base_probability": 0.4,
                    "effective_probability": 0.7,
                    "base_summary": {"p_true": 0.4},
                    "effective_summary": {"p_true": 0.7},
                    "odds_ratio_shift": 3.5,
                    "equivalent_effect_shift": 0.3,
                    "minimum_effect_target": 1.0,
                    "minimum_effect_achieved": True,
                    "option_rank_before": None,
                    "option_rank_after": None,
                }
            ],
        ),
    )

    result = render_prior_realized_effects(gen_dir, generation=3)

    assert "gen 2" in result
    assert "TfidfVectorizer_use_idf" in result
    assert "p_true 0.4→0.7" in result


def test_render_prior_realized_effects_renders_empty_normalized_plan(
    tmp_path: Path,
) -> None:
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=0, touched_targets=0, empty_plan=True),
    )

    result = render_prior_realized_effects(gen_dir, generation=1)

    assert "empty" in result.lower()


def _make_boolean_effect(idx: int) -> dict[str, object]:
    return {
        "chunk_id": "tier1.global",
        "target": f"Algo_{idx}_flag",
        "effect_kind": "boolean_prior_shift",
        "requested_strength": "moderate",
        "confidence": 0.7,
        "rationale": f"Effect {idx}.",
        "option_idx": None,
        "option_label": None,
        "base_probability": 0.3,
        "effective_probability": 0.7,
        "base_summary": {"p_true": 0.3},
        "effective_summary": {"p_true": 0.7},
        "odds_ratio_shift": 5.4,
        "equivalent_effect_shift": 0.4,
        "minimum_effect_target": 1.0,
        "minimum_effect_achieved": True,
        "option_rank_before": None,
        "option_rank_after": None,
    }


def test_render_prior_realized_effects_default_max_effects_is_16(
    tmp_path: Path,
) -> None:
    """With 20 effects the default max_effects=16 should show 16 effects only."""
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    effects = [_make_boolean_effect(i) for i in range(20)]

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=0, touched_targets=20, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(generation=0, effects=effects),
    )

    result = render_prior_realized_effects(gen_dir, generation=1)

    assert "Algo_15_flag" in result
    assert "Algo_16_flag" not in result
    assert "omitted" not in result

    result_all = render_prior_realized_effects(gen_dir, generation=1, max_effects=20)
    assert "Algo_19_flag" in result_all
    assert "omitted" not in result_all


def test_render_prior_realized_effects_no_truncation_at_16_effects(
    tmp_path: Path,
) -> None:
    """Exactly 16 effects must all appear with no omission note (boundary check)."""
    gen_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0001"
    prior_dir = tmp_path / "artifacts" / "hyperpriors" / "gen_0000"
    effects = [_make_boolean_effect(i) for i in range(16)]

    _write_json(
        prior_dir / "effective_policy_summary.json",
        _summary_payload(generation=0, touched_targets=16, empty_plan=False),
    )
    _write_json(
        prior_dir / "effective_policy_effects.json",
        _effects_payload(generation=0, effects=effects),
    )

    result = render_prior_realized_effects(gen_dir, generation=1)
    assert "omitted" not in result
