"""Scope labels, change lines and the memory stage."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from hypergoal.metrics.spec import MetricSpec
import hypergoal.optimization.hyperpriors.prompts as prompts_package
from hypergoal.optimization.evidence.types import ExecutionStatusStr, PipelineEvidence
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.evidence_projection import (
    build_algorithm_summaries,
    build_cluster_digest,
    format_signed_change,
    render_algorithm_coverage_text,
    render_algorithm_trajectory_digest_text,
    render_cluster_trajectory_digest_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.context.memory import (
    load_prior_memories,
    validate_generation_memory_payload,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.errors import (
    HierarchicalStageValidationError,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.prompting.variables import (
    _primary_objective_name,
    _render_prior_memories,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.stages.generation_memory import (
    _format_delta,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface import (
    render_cluster_cards_text,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.surface.formatting import (
    render_change_lines,
    render_delta_lines,
)
from hypergoal.optimization.hyperpriors.strategies.hierarchical.types import (
    ClusterDescriptor,
    ClusterInventorySurface,
    PriorMemoryEntry,
)

_CLUSTER_ID = "matrix_to_label"
_OTHER_CLUSTER_ID = "document_to_matrix"


def _evidence(
    evaluation_id: str,
    *,
    generation: int,
    algorithms: tuple[str, ...] = ("Vectorizer", "Classifier"),
    fitness: float | None = 0.8,
    status: ExecutionStatusStr = "SUCCESS",
) -> PipelineEvidence:
    return PipelineEvidence(
        run_id="run-1",
        evaluation_id=evaluation_id,
        generation=generation,
        pipeline_repr=" -> ".join(f"{name}()" for name in algorithms),
        pipeline_json={
            "algorithms": [{"name": name, "params": {}} for name in algorithms]
        },
        pipeline_hash=evaluation_id,
        source="hyperpriors_effective",
        sampler_trace={},
        status=status,
        fitness=(fitness,) if fitness is not None else None,
        error_type=None if status == "SUCCESS" else status,
        error_message=None if status == "SUCCESS" else "failed",
    )


def _cluster(
    cluster_id: str = _CLUSTER_ID,
    algorithm_ids: tuple[str, ...] = ("Classifier", "OtherClassifier"),
) -> ClusterDescriptor:
    return ClusterDescriptor(
        cluster_id=cluster_id,
        normalized_input_types=("matrix_continuous_dense",),
        normalized_output_type="vector_categorical",
        algorithm_ids=algorithm_ids,
        reachable_from_root=True,
        can_reach_end=True,
        min_depth_from_root=2,
        min_depth_to_end=1,
    )


def _run_evidence() -> tuple[PipelineEvidence, ...]:
    """Gens 0–4: the cluster's best (0.862) is reached first in gen 2, again in gen 4."""

    return (
        _evidence("g0-a", generation=0, fitness=0.5),
        _evidence("g1-a", generation=1, fitness=0.7),
        _evidence("g2-a", generation=2, fitness=0.862),
        _evidence("g3-a", generation=3, fitness=0.6),
        _evidence("g3-b", generation=3, fitness=0.7),
        _evidence("g4-a", generation=4, fitness=0.862),
        _evidence("g4-b", generation=4, fitness=None, status="ERROR"),
    )


def _window(evidence: tuple[PipelineEvidence, ...]) -> tuple[PipelineEvidence, ...]:
    return tuple(item for item in evidence if item.generation >= 3)


def _cards(
    *,
    evidence_window: tuple[PipelineEvidence, ...],
    all_evidence: tuple[PipelineEvidence, ...],
    clusters: tuple[ClusterDescriptor, ...] = (_cluster(),),
) -> str:
    return render_cluster_cards_text(
        ClusterInventorySurface(
            run_id="run-1", generation=5, clusters=clusters, max_focused_clusters=1
        ),
        semantic_type_glossary={},
        cluster_digest=build_cluster_digest(
            evidence_window=evidence_window,
            clusters=clusters,
            all_evidence=all_evidence,
        ),
    )


# --- Change lines ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "precision", "expected"),
    (
        (0.0, 2, "+0.00"),
        (-0.0001, 3, "+0.000"),
        (-0.05, 2, "-0.05"),
        (0.0520001, 3, "+0.052"),
        (None, 3, "—"),
        (True, 3, "—"),
    ),
)
def test_format_signed_change_signs_and_folds_negative_zero(
    value: object, precision: int, expected: str
) -> None:
    assert format_signed_change(value, precision=precision) == expected


def test_render_change_lines_names_the_compared_generations() -> None:
    trajectory = ({"generation": 3, "evaluations": 20}, {"generation": 4})

    assert render_change_lines(
        trajectory=trajectory,
        delta_mean_fitness=0.052,
        delta_best_fitness=0.0,
        delta_success_rate=-0.05,
        indent="  ",
    ) == [
        "  - change in mean fitness (gen 3 → gen 4): +0.052",
        "  - change in best fitness (gen 3 → gen 4): +0.000",
        "  - change in success rate (gen 3 → gen 4): -0.05",
    ]
    with pytest.raises(ValueError, match="at least two trajectory bins"):
        render_change_lines(
            trajectory=trajectory[:1],
            delta_mean_fitness=None,
            delta_best_fitness=None,
            delta_success_rate=None,
        )


def test_single_chunk_delta_lines_are_unchanged() -> None:
    assert render_delta_lines(
        delta_mean_fitness=0.052,
        delta_best_fitness=-0.0,
        delta_success_rate=0.0,
    ) == [
        "- mean fitness over window: +0.052",
        "- best fitness over window: -0.000",
        "- success rate over window: 0.00",
    ]


# --- Stage-1 cards ---------------------------------------------------------------


def test_cluster_digest_records_run_totals_with_earliest_best_generation() -> None:
    run = _run_evidence()

    digest = build_cluster_digest(
        evidence_window=_window(run), clusters=(_cluster(),), all_evidence=run
    )

    assert digest["window_generations"] == (3, 4)
    (entry,) = digest["clusters"]
    assert entry["evaluations"] == 4
    assert {
        key: entry[key]
        for key in (
            "run_evaluations",
            "run_successes",
            "run_failures",
            "run_best_fitness",
            "run_best_generation",
        )
    } == {
        "run_evaluations": 7,
        "run_successes": 6,
        "run_failures": 1,
        "run_best_fitness": 0.862,
        "run_best_generation": 2,
    }
    assert "attribution_scope" not in entry


def test_cluster_card_labels_every_evidence_block_with_its_scope() -> None:
    run = _run_evidence()

    lines = _cards(evidence_window=_window(run), all_evidence=run).splitlines()

    assert lines[3:] == [
        "Algorithm coverage (all gens): 1 of 2 evaluated (50.0%) | 1 untested",
        "Depth: from_root=2, to_end=1",
        "Run totals (all gens): 7 evaluations | 6 successes | 1 failures | "
        "best=0.862 (gen 2)",
        "Pipeline-conditioned evidence (gens 3–4): 4 evaluations | 3 successes | "
        "1 failures",
        "Aggregate fitness (gens 3–4): best=0.862 | mean=0.721",
        "Recent trajectory (gens 3–4):",
        "- gen 3: evals=2, success=1.00, mean=0.650, best=0.700",
        "- gen 4: evals=2, success=0.50, mean=0.862, best=0.862",
        "Raw deltas:",
        "- change in mean fitness (gen 3 → gen 4): +0.212",
        "- change in best fitness (gen 3 → gen 4): +0.162",
        "- change in success rate (gen 3 → gen 4): -0.50",
        "Failures (gens 3–4): raising step not recorded: ERROR 1",
        "Top failure message (gens 3–4): ERROR 1, raising step not recorded: failed",
    ]
    assert "attribution=" not in "\n".join(lines)
    assert "over window" not in "\n".join(lines)


def test_cluster_card_without_window_evaluations_shows_one_evidence_line() -> None:
    run = _run_evidence()
    idle = _cluster(_OTHER_CLUSTER_ID, ("Idle",))

    gen0 = _cards(evidence_window=(), all_evidence=(), clusters=(idle,))
    later = _cards(evidence_window=_window(run), all_evidence=run, clusters=(idle,))

    assert gen0.splitlines()[-1] == (
        "Pipeline-conditioned evidence (no completed gens): 0 evaluations"
    )
    assert later.splitlines()[-1] == (
        "Pipeline-conditioned evidence (gens 3–4): 0 evaluations"
    )
    # Run totals that equal the window's evidence are not repeated.
    assert "Run totals" not in gen0 + later
    assert "Recent trajectory" not in gen0 + later


def test_cluster_cards_reject_a_digest_without_its_window_span() -> None:
    with pytest.raises(ValueError, match="window_generations"):
        render_cluster_cards_text(
            ClusterInventorySurface(
                run_id="run-1",
                generation=5,
                clusters=(_cluster(),),
                max_focused_clusters=1,
            ),
            semantic_type_glossary={},
            cluster_digest={"clusters": []},
        )


# --- Memory digests --------------------------------------------------------------


def _memory_inputs(
    evidence_window: tuple[PipelineEvidence, ...],
    all_evidence: tuple[PipelineEvidence, ...],
) -> tuple[dict[str, object], dict[str, tuple[dict[str, object], ...]]]:
    clusters = (_cluster(), _cluster(_OTHER_CLUSTER_ID, ("Idle",)))
    digest = build_cluster_digest(
        evidence_window=evidence_window,
        clusters=clusters,
        all_evidence=all_evidence,
    )
    summaries = {
        cluster.cluster_id: build_algorithm_summaries(
            evidence_window=evidence_window,
            cluster=cluster,
            all_evidence=all_evidence,
            exclude_inactive_nested=True,
        )
        for cluster in clusters
    }
    return digest, summaries


def test_memory_digests_label_the_window_and_skip_algorithms_without_evidence() -> None:
    run = (
        *_run_evidence(),
        _evidence("g4-c", generation=4, fitness=0.6),
        _evidence(
            "g4-other", generation=4, algorithms=("Vectorizer", "OtherClassifier")
        ),
    )
    focused = (_CLUSTER_ID, _OTHER_CLUSTER_ID)
    digest, summaries = _memory_inputs(_window(run), run)

    assert render_cluster_trajectory_digest_text(
        cluster_digest=digest, focused_cluster_ids=focused
    ).splitlines() == [
        "Recent window (gens 3–4):",
        f"{_CLUSTER_ID}: gen 3: evals=2, success=1.00, mean=0.650, best=0.700; "
        "gen 4: evals=4, success=0.75, mean=0.754, best=0.862 | "
        "change (gen 3 → gen 4): mean=+0.104, best=+0.162, success rate=-0.25",
        f"{_OTHER_CLUSTER_ID}: no evaluations in this window",
    ]
    assert render_algorithm_trajectory_digest_text(
        summaries_by_cluster=summaries,
        focused_cluster_ids=focused,
        window_generations=(3, 4),
    ).splitlines() == [
        "Recent window (gens 3–4); algorithms without evaluations in this window "
        "are not listed:",
        f"Cluster {_CLUSTER_ID}:",
        "  Classifier: gen 3: evals=2, success=1.00, mean=0.650, best=0.700; "
        "gen 4: evals=3, success=0.67, mean=0.731, best=0.862 | "
        "change (gen 3 → gen 4): mean=+0.081, best=+0.162, success rate=-0.33",
        "  OtherClassifier: gen 4: evals=1, success=1.00, mean=0.800, best=0.800",
        f"Cluster {_OTHER_CLUSTER_ID}:",
        "  no evaluations in this window",
    ]
    assert render_algorithm_coverage_text(
        summaries_by_cluster=summaries, focused_cluster_ids=(_CLUSTER_ID,)
    ).splitlines()[0] == ("Algorithm coverage in focused clusters (all gens):")


def test_memory_digest_change_rounding_to_zero_is_positive() -> None:
    window = (
        _evidence("g3", generation=3, fitness=0.7),
        _evidence("g4", generation=4, fitness=0.7),
    )
    digest, _ = _memory_inputs(window, window)

    rendered = render_cluster_trajectory_digest_text(
        cluster_digest=digest, focused_cluster_ids=(_CLUSTER_ID,)
    )

    assert rendered.endswith(
        "change (gen 3 → gen 4): mean=+0.000, best=+0.000, success rate=+0.00"
    )


def test_memory_digests_before_any_completed_generation() -> None:
    digest, summaries = _memory_inputs((), ())

    assert (
        render_cluster_trajectory_digest_text(
            cluster_digest=digest, focused_cluster_ids=(_CLUSTER_ID,)
        )
        == "No completed generations yet."
    )
    assert (
        render_algorithm_trajectory_digest_text(
            summaries_by_cluster=summaries,
            focused_cluster_ids=(_CLUSTER_ID,),
            window_generations=None,
        )
        == "No completed generations yet."
    )


# --- Memory tags ------------------------------------------------------------------


def _memory(
    generation: int,
    *,
    generation_best: float | None,
    best_so_far: float | None,
) -> PriorMemoryEntry:
    return PriorMemoryEntry(
        generation=generation,
        summary=f"summary {generation}",
        observed_generation=generation - 1,
        generation_best_fitness=generation_best,
        best_so_far_fitness=best_so_far,
    )


def test_prior_memories_tag_observed_fitness_and_best_so_far_change() -> None:
    rendered = _render_prior_memories(
        (
            _memory(3, generation_best=0.8376, best_so_far=0.8376),
            _memory(4, generation_best=0.8523, best_so_far=0.8523),
            _memory(6, generation_best=0.8581, best_so_far=0.8616),
            _memory(7, generation_best=0.8918, best_so_far=0.8918),
        ),
        current_generation=8,
        objective_name="f1_macro",
    )

    assert rendered.splitlines() == [
        "Showing decision gens 3–7 of 8; decision gens 0–2 omitted; "
        "no continuity record for decision gen 5:",
        "- [decision gen 3 | after observing gen 2: generation best f1_macro=0.838, "
        "best-so-far=0.838] summary 3",
        "- [decision gen 4 | after observing gen 3: generation best f1_macro=0.852, "
        "best-so-far=0.852 (+0.015)] summary 4",
        "- [decision gen 6 | after observing gen 5: generation best f1_macro=0.858, "
        "best-so-far=0.862] summary 6",
        "- [decision gen 7 | after observing gen 6: generation best f1_macro=0.892, "
        "best-so-far=0.892 (+0.030)] summary 7",
    ]
    assert "best_f1" not in rendered


def test_prior_memories_name_trailing_gaps_and_missing_fitness() -> None:
    rendered = _render_prior_memories(
        (
            PriorMemoryEntry(generation=0, summary="cold start"),
            _memory(1, generation_best=None, best_so_far=None),
        ),
        current_generation=4,
        objective_name="accuracy",
    )

    assert rendered.splitlines() == [
        "Showing decision gens 0–1 of 4; no continuity record for decision gens 2, 3:",
        "- [decision gen 0 | no prior evidence] cold start",
        "- [decision gen 1 | after observing gen 0: fitness not recorded] summary 1",
    ]


def test_prior_memories_render_a_missing_generation_best() -> None:
    rendered = _render_prior_memories(
        (_memory(2, generation_best=None, best_so_far=0.5),),
        current_generation=3,
        objective_name="accuracy",
    )

    assert rendered.splitlines() == [
        "Showing decision gen 2 of 3; decision gens 0–1 omitted:",
        "- [decision gen 2 | after observing gen 1: generation best accuracy=—, "
        "best-so-far=0.500] summary 2",
    ]


def test_primary_objective_is_the_first_declared_objective() -> None:
    objectives = (
        MetricSpec(name="f1_macro", module="m", maximize=True, signature={}),
        MetricSpec(name="latency", module="m", maximize=False, signature={}),
    )

    assert _primary_objective_name(objectives) == "f1_macro"
    with pytest.raises(ValueError, match="no objectives"):
        _primary_objective_name(())


def test_memory_loader_keeps_missing_generation_best_and_skips_rejected_gens(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts" / "hyperpriors"
    accepted = root / "gen_0001" / "generation_memory"
    rejected = root / "gen_0002" / "generation_memory"
    accepted.mkdir(parents=True)
    rejected.mkdir(parents=True)
    (accepted / "decision.json").write_text(
        json.dumps(
            {
                "continuity_summary": "kept focus",
                "observed_generation": 0,
                "best_so_far_fitness": 0.75,
            }
        ),
        encoding="utf-8",
    )
    (rejected / "failure.json").write_text(
        json.dumps({"stage": "generation_memory", "fatal": False}), encoding="utf-8"
    )

    assert load_prior_memories(
        artifacts_root=tmp_path / "artifacts", generation=3, limit=5
    ) == (
        PriorMemoryEntry(
            generation=1,
            summary="kept focus",
            observed_generation=0,
            generation_best_fitness=None,
            best_so_far_fitness=0.75,
        ),
    )


# --- Memory validator ------------------------------------------------------------


def _validate(continuity_summary: str) -> str:
    return validate_generation_memory_payload(
        payload={"reasoning": "r", "continuity_summary": continuity_summary},
        cluster_assessment_summary="s1",
        algorithm_assessment_summary="s2",
        parameter_refinement_summary="s3",
    ).continuity_summary


@pytest.mark.parametrize(
    "summary",
    (
        "Weak priors toward fit_prior=false/force_alpha=true nudges were kept.",
        'Set "alpha" lower and adjusted the blend.',
        "Raised class weight= balanced.",
        "Kept my_chunk_ids, option_index and chunk_identifier unchanged.",
        "Spent max_actions on two clusters.",
    ),
)
def test_memory_validator_accepts_parameter_names_and_identifier_fragments(
    summary: str,
) -> None:
    assert _validate(summary) == summary


@pytest.mark.parametrize(
    ("summary", "token"),
    (
        ("Focused chunk_id=abc again.", "chunk_id"),
        ("Moved OPTION_IDX 3 up.", "option_idx"),
        ('Spent the "max_actions" budget.', '"max_actions"'),
    ),
)
def test_memory_validator_rejects_runtime_identifiers(summary: str, token: str) -> None:
    with pytest.raises(HierarchicalStageValidationError) as exc:
        _validate(summary)

    assert exc.value.details == {"forbidden_token": token}


def test_memory_contract_names_only_identifiers_the_validator_rejects() -> None:
    contract_path = (
        Path(prompts_package.__file__).parent
        / "hierarchical"
        / "generation_memory"
        / "prompt_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    (rule,) = [rule for rule in contract["binding_rules"] if "chunk_id" in rule]

    named = re.findall(r"\b[a-z]+_[a-z]+\b", rule)

    assert named == ["chunk_id", "option_idx"]
    for identifier in named:
        with pytest.raises(HierarchicalStageValidationError):
            _validate(f"Kept {identifier} unchanged.")


def test_hierarchical_prompts_never_forbid_a_parameter_name() -> None:
    root = Path(prompts_package.__file__).parent / "hierarchical"
    offenders = [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*"))
        if path.suffix in {".txt", ".json"}
        and re.search(r"\balpha\b", path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


def test_memory_outcome_deltas_never_render_negative_zero() -> None:
    assert _format_delta(0.8 - 1e-9, 0.8) == "+0.000 (0.800→0.800)"
    assert _format_delta(0.812, 0.8) == "+0.012 (0.800→0.812)"
    assert _format_delta(None, 0.8) == "unavailable"
