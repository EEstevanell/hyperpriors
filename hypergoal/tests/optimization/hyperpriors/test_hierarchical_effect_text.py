"""Hierarchical rendering of earlier interventions' effects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hypergoal.optimization.hyperpriors.prompts as prompts_package
import hypergoal.optimization.hyperpriors.strategies.hierarchical as hierarchical_package
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    GenerationEvaluationCounts,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalHyperpriorError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.effect_text import (
    AlgorithmOddsRequest,
    load_algorithm_odds_requests,
    render_algorithm_request_history,
    render_generation_request_fragment,
    render_odds_request,
    render_parameter_effect_history,
    render_prior_parameter_effects,
)

_RETIRED_EFFECT_FRAGMENTS = (
    "base saturation",
    "effect not applicable",
    "effect not realized",
    "effect realized",
    "classify_realized_effect_status",
    "% share",
    "Pattern note",
)


def _effect(**fields: object) -> dict[str, object]:
    return {
        "chunk_id": "tier1.global",
        "requested_strength": "moderate",
        "confidence": 0.7,
        "rationale": None,
        "option_idx": None,
        "option_label": None,
        "base_probability": None,
        "effective_probability": None,
        "base_summary": None,
        "effective_summary": None,
        "odds_ratio_shift": None,
        "equivalent_effect_shift": None,
        "minimum_effect_target": None,
        "minimum_effect_achieved": None,
        "option_rank_before": None,
        "option_rank_after": None,
        **fields,
    }


def _algorithm_request(
    algorithm_id: str, *, requested_odds: float, strength: str = "moderate"
) -> dict[str, object]:
    return _effect(
        target="__ALGORITHM_GLOBAL__",
        effect_kind="categorical_odds_shift",
        requested_strength=strength,
        option_idx=0,
        option_label=algorithm_id,
        base_probability=0.1,
        effective_probability=0.1,
        odds_ratio_shift=1.0,
        minimum_effect_target=requested_odds,
        minimum_effect_achieved=False,
    )


def _categorical(
    target: str, label: str, *, requested_odds: float, achieved_odds: float
) -> dict[str, object]:
    return _effect(
        target=target,
        effect_kind="categorical_odds_shift",
        requested_strength="weak",
        option_idx=1,
        option_label=label,
        base_probability=0.5,
        effective_probability=0.6,
        odds_ratio_shift=achieved_odds,
        minimum_effect_target=requested_odds,
        minimum_effect_achieved=False,
    )


_NUMERIC_PRIOR = _effect(
    target="AlgA_learning_rate",
    effect_kind="numeric_prior_shift",
    requested_strength="weak",
    base_summary={"mean": 5.05, "dev": 1.65},
    effective_summary={"mean": 3.02, "dev": 1.83},
    minimum_effect_target=0.5,
    minimum_effect_achieved=True,
)
_BOOLEAN_PRIOR = _effect(
    target="AlgB_bootstrap",
    effect_kind="boolean_prior_shift",
    base_probability=0.5,
    effective_probability=0.8,
    base_summary={"p_true": 0.5},
    effective_summary={"p_true": 0.8},
    odds_ratio_shift=4.0,
    minimum_effect_target=1.0,
    minimum_effect_achieved=True,
)
_DIVERSIFY = _effect(
    target="AlgA_max_df",
    effect_kind="numeric_diversify",
    base_summary={"min": 0.1, "max": 1.0},
    effective_summary={"min": 0.1, "max": 1.0},
)
_CLAMP = _effect(
    target="AlgB_n_estimators",
    effect_kind="numeric_clamp",
    requested_strength=None,
    base_summary={"min": 10.0, "max": 500.0},
    effective_summary={"min": 50.0, "max": 200.0},
)
_PRIOR_ACTIONS = (
    {
        "type": "SetNumericPrior",
        "chunk_id": "tier1.global",
        "target": "AlgA_learning_rate",
        "mean": 1.0,
        "dev": 2.0,
        "strength": "weak",
        "confidence": 0.7,
        "rationale": None,
    },
    {
        "type": "SetBooleanPrior",
        "chunk_id": "tier1.global",
        "target": "AlgB_bootstrap",
        "p_true": 0.8,
        "strength": "moderate",
        "confidence": 0.7,
        "rationale": None,
    },
)


def _write_generation(
    root: Path,
    generation: int,
    *,
    effects: list[dict[str, object]],
    actions: tuple[dict[str, object], ...] | None = None,
) -> None:
    final_dir = root / f"gen_{generation:04d}" / "final"
    final_dir.mkdir(parents=True)
    (final_dir / "effective_policy_effects.json").write_text(
        json.dumps(
            {
                "schema_version": "hyperpriors.effective_policy_effects",
                "run_id": "run-1",
                "generation": generation,
                "created_at_utc": "2026-10-21T00:00:00Z",
                "strategy": "hierarchical",
                "touched_targets": len(effects),
                "effects": effects,
            }
        ),
        encoding="utf-8",
    )
    if actions is not None:
        (final_dir / "action_envelope.json").write_text(
            json.dumps(
                {
                    "schema_version": "hyperpriors.action_envelope",
                    "run_id": "run-1",
                    "generation": generation,
                    "notes": None,
                    "constraints": [],
                    "actions": list(actions),
                }
            ),
            encoding="utf-8",
        )


def _counts(total: int, **by_algorithm: int) -> GenerationEvaluationCounts:
    return GenerationEvaluationCounts(total=total, by_algorithm=by_algorithm)


def test_load_algorithm_odds_requests_reads_requested_generations_only(
    tmp_path: Path,
) -> None:
    _write_generation(
        tmp_path,
        2,
        effects=[_algorithm_request("AlgA", requested_odds=6.0, strength="strong")],
    )
    _write_generation(
        tmp_path,
        3,
        effects=[
            _algorithm_request("AlgA", requested_odds=1 / 3),
            _algorithm_request("AlgB", requested_odds=1.5, strength="weak"),
            _categorical("AlgA_penalty", "l2", requested_odds=3.0, achieved_odds=3.0),
        ],
    )
    _write_generation(
        tmp_path, 4, effects=[_algorithm_request("AlgC", requested_odds=3.0)]
    )

    requests = load_algorithm_odds_requests(
        tmp_path / "gen_0005", generations=[3, 2, 9]
    )

    assert requests == {
        "AlgA": (
            AlgorithmOddsRequest(generation=2, strength="strong", requested_odds=6.0),
            AlgorithmOddsRequest(
                generation=3, strength="moderate", requested_odds=1 / 3
            ),
        ),
        "AlgB": (
            AlgorithmOddsRequest(generation=3, strength="weak", requested_odds=1.5),
        ),
    }
    assert load_algorithm_odds_requests(None, generations=[3]) == {}


def test_load_algorithm_odds_requests_rejects_missing_requested_multiplier(
    tmp_path: Path,
) -> None:
    request = _algorithm_request("AlgA", requested_odds=3.0)
    request["minimum_effect_target"] = None
    _write_generation(tmp_path, 1, effects=[request])

    with pytest.raises(HierarchicalHyperpriorError, match="lacks a value"):
        load_algorithm_odds_requests(tmp_path / "gen_0002", generations=[1])


def test_recorded_effects_must_be_readable_and_schema_valid(tmp_path: Path) -> None:
    final_dir = tmp_path / "gen_0001" / "final"
    final_dir.mkdir(parents=True)
    effects_path = final_dir / "effective_policy_effects.json"

    effects_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(HierarchicalHyperpriorError, match="unreadable") as unreadable:
        load_algorithm_odds_requests(tmp_path / "gen_0002", generations=[1])
    assert unreadable.value.details["path"] == str(effects_path)

    effects_path.write_text(json.dumps({"effects": []}), encoding="utf-8")
    with pytest.raises(HierarchicalHyperpriorError, match="schema"):
        render_prior_parameter_effects(tmp_path / "gen_0002", 2, max_effects=None)


def test_render_odds_request_formats_multiplier_and_strength() -> None:
    assert (
        render_odds_request(
            AlgorithmOddsRequest(generation=3, strength="strong", requested_odds=6.0)
        )
        == "requested odds ×6 (strong)"
    )
    assert (
        render_odds_request(
            AlgorithmOddsRequest(
                generation=3, strength="moderate", requested_odds=0.3333333333333333
            )
        )
        == "requested odds ÷3 (moderate)"
    )
    assert (
        render_odds_request(
            AlgorithmOddsRequest(generation=3, strength="weak", requested_odds=1.5)
        )
        == "requested odds ×1.5 (weak)"
    )


def test_render_generation_request_fragment_reports_evaluations_received() -> None:
    request = AlgorithmOddsRequest(generation=4, strength="moderate", requested_odds=3)

    assert (
        render_generation_request_fragment(
            generation=4,
            counts=_counts(20, AlgA=0),
            algorithm_id="AlgA",
            request=request,
        )
        == "gen 4: 0 of 20 evals | requested odds ×3 (moderate)"
    )
    assert (
        render_generation_request_fragment(
            generation=3,
            counts=_counts(20, AlgA=15),
            algorithm_id="AlgA",
            request=None,
        )
        == "gen 3: 15 of 20 evals | no request"
    )
    assert (
        render_generation_request_fragment(
            generation=4,
            counts=_counts(20, AlgA=2),
            algorithm_id="AlgA",
            request=request,
            nested=True,
        )
        == "gen 4: 2 of 20 evals | requested odds ×3 (moderate), "
        "no effect on nested selection"
    )
    with pytest.raises(ValueError, match="gen 4 rendered for gen 3"):
        render_generation_request_fragment(
            generation=3, counts=_counts(20), algorithm_id="AlgA", request=request
        )


def test_render_prior_parameter_effects_formats_each_kind(tmp_path: Path) -> None:
    _write_generation(
        tmp_path,
        4,
        effects=[
            _algorithm_request("AlgA", requested_odds=3.0),
            _categorical(
                "AlgC_weights",
                "uniform",
                requested_odds=1.5,
                achieved_odds=1.4999999999999998,
            ),
            _categorical(
                "AlgC_algorithm", "brute", requested_odds=1 / 1.5, achieved_odds=0.5
            ),
            _NUMERIC_PRIOR,
            _BOOLEAN_PRIOR,
            _DIVERSIFY,
            _CLAMP,
        ],
        actions=_PRIOR_ACTIONS,
    )

    rendered = render_prior_parameter_effects(
        tmp_path / "gen_0005", 5, max_effects=None
    )

    assert rendered == (
        "Prior generation (gen 4) parameter-level effects (6):\n"
        "- AlgC_weights=uniform: requested odds ×1.5 (weak) → sampling odds ×1.5\n"
        "- AlgC_algorithm=brute: requested odds ÷1.5 (weak) → sampling odds ÷2\n"
        "- AlgA_learning_rate: weak numeric prior, requested mean 1, dev 2"
        " → sampling mean 5.05→3.02, dev 1.65→1.83\n"
        "- AlgB_bootstrap: moderate boolean prior, requested p_true 0.8"
        " → sampling p_true 0.5→0.8\n"
        "- AlgA_max_df: numeric diversify → learned distribution replaced by uniform"
        " [0.1, 1]\n"
        "- AlgB_n_estimators: numeric clamp → draws restricted to [50, 200]"
    )
    for retired in (*_RETIRED_EFFECT_FRAGMENTS, "__ALGORITHM_GLOBAL__"):
        assert retired not in rendered


def test_render_prior_parameter_effects_counts_effects_beyond_the_limit(
    tmp_path: Path,
) -> None:
    _write_generation(tmp_path, 1, effects=[_DIVERSIFY, _CLAMP, _DIVERSIFY])

    rendered = render_prior_parameter_effects(tmp_path / "gen_0002", 2, max_effects=2)

    lines = rendered.splitlines()
    assert lines[0] == "Prior generation (gen 1) parameter-level effects (3):"
    assert len(lines) == 4
    assert lines[-1] == "- +1 more not shown"


def test_render_prior_parameter_effects_fallbacks(tmp_path: Path) -> None:
    gen_dir = tmp_path / "gen_0002"
    assert (
        render_prior_parameter_effects(gen_dir, 0, max_effects=None)
        == "No prior generation effects available."
    )
    assert (
        render_prior_parameter_effects(None, 2, max_effects=None)
        == "No prior generation effects available."
    )
    assert (
        render_prior_parameter_effects(gen_dir, 2, max_effects=None)
        == "No prior generation effects recorded."
    )

    _write_generation(
        tmp_path, 1, effects=[_algorithm_request("AlgA", requested_odds=3.0)]
    )
    assert render_prior_parameter_effects(gen_dir, 2, max_effects=None) == (
        "No parameter-level effects recorded in the prior generation (gen 1)."
    )


def test_render_prior_parameter_effects_requires_the_accepted_prior_request(
    tmp_path: Path,
) -> None:
    _write_generation(tmp_path, 1, effects=[_NUMERIC_PRIOR])
    with pytest.raises(
        HierarchicalHyperpriorError, match="no accepted action envelope"
    ):
        render_prior_parameter_effects(tmp_path / "gen_0002", 2, max_effects=None)

    _write_generation(tmp_path, 2, effects=[_NUMERIC_PRIOR], actions=())
    with pytest.raises(HierarchicalHyperpriorError, match="no accepted action"):
        render_prior_parameter_effects(tmp_path / "gen_0003", 3, max_effects=None)


def test_render_algorithm_request_history_reports_evaluations_received(
    tmp_path: Path,
) -> None:
    _write_generation(
        tmp_path,
        2,
        effects=[
            _algorithm_request("AlgB", requested_odds=6.0, strength="strong"),
            _algorithm_request("AlgA", requested_odds=3.0),
        ],
    )
    _write_generation(
        tmp_path, 3, effects=[_algorithm_request("AlgA", requested_odds=1 / 3)]
    )
    _write_generation(tmp_path, 4, effects=[_DIVERSIFY])

    rendered = render_algorithm_request_history(
        tmp_path / "gen_0005",
        5,
        evaluation_counts={
            2: _counts(20, AlgA=0, AlgB=16),
            3: _counts(20, AlgA=2),
            4: _counts(20),
        },
        nested_algorithm_ids=frozenset({"AlgB"}),
    )

    assert rendered == (
        "Algorithm odds requests in gens 2–4, most recently requested first "
        "(2 algorithms):\n"
        "- AlgA: gen 2: 0 of 20 evals | requested odds ×3 (moderate); "
        "gen 3: 2 of 20 evals | requested odds ÷3 (moderate)\n"
        "- AlgB: gen 2: 16 of 20 evals | requested odds ×6 (strong), "
        "no effect on nested selection"
    )


def test_render_algorithm_request_history_counts_algorithms_not_shown(
    tmp_path: Path,
) -> None:
    _write_generation(
        tmp_path,
        0,
        effects=[
            _algorithm_request(algorithm_id, requested_odds=3.0)
            for algorithm_id in ("AlgA", "AlgB", "AlgC")
        ],
    )

    rendered = render_algorithm_request_history(
        tmp_path / "gen_0001",
        1,
        evaluation_counts={0: _counts(10, AlgA=4)},
        nested_algorithm_ids=frozenset(),
        max_algorithms=2,
    )

    assert rendered.splitlines() == [
        "Algorithm odds requests in gen 0, most recently requested first "
        "(3 algorithms):",
        "- AlgA: gen 0: 4 of 10 evals | requested odds ×3 (moderate)",
        "- AlgB: gen 0: 0 of 10 evals | requested odds ×3 (moderate)",
        "- +1 more algorithm not shown",
    ]
    with pytest.raises(HierarchicalHyperpriorError, match="no evaluation counts"):
        render_algorithm_request_history(
            tmp_path / "gen_0001",
            1,
            evaluation_counts={},
            nested_algorithm_ids=frozenset(),
        )
    assert (
        render_algorithm_request_history(
            tmp_path / "gen_0000",
            0,
            evaluation_counts={},
            nested_algorithm_ids=frozenset(),
        )
        == "No recent algorithm-level effect history available."
    )


def test_render_parameter_effect_history_newest_first_with_more_marker(
    tmp_path: Path,
) -> None:
    _write_generation(tmp_path, 1, effects=[_CLAMP])
    _write_generation(
        tmp_path,
        2,
        effects=[
            _algorithm_request("AlgA", requested_odds=3.0),
            _categorical(
                "AlgC_weights", "uniform", requested_odds=1.5, achieved_odds=1.5
            ),
            _NUMERIC_PRIOR,
        ],
    )
    _write_generation(tmp_path, 3, effects=[_BOOLEAN_PRIOR, _DIVERSIFY])

    rendered = render_parameter_effect_history(tmp_path / "gen_0004", 4, max_effects=4)

    assert rendered == (
        "Parameter-level effects in gens 1–3, newest first (5):\n"
        "- gen 3 AlgB_bootstrap: moderate boolean prior\n"
        "- gen 3 AlgA_max_df: numeric diversify, uniform [0.1, 1]\n"
        "- gen 2 AlgC_weights=uniform: requested odds ×1.5 (weak)\n"
        "- gen 2 AlgA_learning_rate: weak numeric prior\n"
        "- +1 more not shown"
    )
    assert (
        render_parameter_effect_history(tmp_path / "gen_0001", 1)
        == "No recent parameter-level effect history available."
    )


def test_stage3_owner_effects_keep_only_the_owner_parameter_effects(
    tmp_path: Path,
) -> None:
    _write_generation(
        tmp_path,
        4,
        effects=[_algorithm_request("AlgA", requested_odds=3.0), _DIVERSIFY, _CLAMP],
    )
    gen_dir = tmp_path / "gen_0005"

    assert render_prior_parameter_effects(
        gen_dir, 5, max_effects=None, owner="AlgA"
    ) == (
        "Prior generation (gen 4) parameter-level effects for this algorithm (1):\n"
        "- AlgA_max_df: numeric diversify → learned distribution replaced by uniform"
        " [0.1, 1]"
    )
    assert render_prior_parameter_effects(
        gen_dir, 5, max_effects=None, owner="AlgC"
    ) == (
        "No parameter-level effects for this algorithm recorded in the prior "
        "generation (gen 4)."
    )


def test_hierarchical_sources_have_no_effect_artifact_labels() -> None:
    roots = (
        Path(hierarchical_package.__file__).parent,
        Path(prompts_package.__file__).parent / "hierarchical",
    )
    offenders = [
        f"{path}: {fragment!r}"
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.suffix in {".py", ".txt", ".json"}
        for fragment in _RETIRED_EFFECT_FRAGMENTS
        if fragment in path.read_text(encoding="utf-8")
    ]

    assert offenders == []
