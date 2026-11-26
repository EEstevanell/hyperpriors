"""Generation-level (AutoGOAL PESearch) learning of the PGE probability model."""

from __future__ import annotations

import itertools
import math
import random
import statistics
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data.ref import DataSourceRef
from hypergoal.core.grammar import (
    BooleanValue,
    CategoricalValue,
    ContinuousValue,
    DiscreteValue,
    build_prefix_graph,
)
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.registry import PIPE_SENTINEL_END, PIPE_SENTINEL_START
from hypergoal.core.typesystem import SemanticType
from hypergoal.metrics.spec import MetricSpec
from hypergoal.observability.search_runtime.model_graph import _build_explored_edges
from hypergoal.observability.search_runtime.reducer import (
    _parse_model_update_history_row,
)
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler, SamplerDecision
from hypergoal.optimization.search.learning import (
    BOOLEAN_FLOOR,
    CATEGORICAL_FLOOR_RATIO,
    DISCRETE_DEV_FLOOR,
    NUMERIC_DEV_FLOOR_RATIO,
    EliteSample,
    apply_generation_update,
    blend_categorical,
    ema_boolean,
    ema_numeric,
    ensure_targets,
    floored_simplex,
    pool_elites,
    validate_learning_factor,
)
from hypergoal.optimization.search.model_updates import (
    ModelUpdateRecord,
    build_model_update_record,
    capture_update_state,
    generation_update_events,
)
from hypergoal.optimization.search.pge import PGESearch
from hypergoal.optimization.search.state import SearchState
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationFailure,
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
)
from hypergoal.runtime.evaluation.executor import ExecutionStatus

# --------------------------------------------------------------------------------------
# AutoGOAL reference updates, transcribed from
# AutoGOAL's ``autogoal/sampling/__init__.py`` (DistributionParam, WeightParam,
# MeanDevParam, UnormalizedWeightParam). They are the ground truth for equivalence.
# --------------------------------------------------------------------------------------


def _autogoal_distribution(weights: list[float], updates: list[int], alpha: float):
    total = sum(weights) or 1
    normalized = [w / total for w in weights]  # DistributionParam.__init__
    for i in updates:  # DistributionParam.update
        normalized[i] += alpha
    total = sum(normalized) or 1
    return [w / total for w in normalized]


def _autogoal_weight(value: float, updates: list[bool], alpha: float) -> float:
    return value * (1 - alpha) + statistics.mean(updates) * alpha


def _autogoal_mean_dev(mean: float, dev: float, updates: list[float], alpha: float):
    new_mean = statistics.mean(updates)
    new_dev = statistics.stdev(updates, new_mean) if len(updates) > 1 else 0
    return mean * (1 - alpha) + new_mean * alpha, dev * (1 - alpha) + new_dev * alpha


def _num(method: str, target: str, value: float, low: float, high: float):
    return SamplerDecision(
        method=method, target=target, value=value, low=low, high=high
    )


def _cat(target: str, index: int, n_options: int) -> SamplerDecision:
    return SamplerDecision(
        method="categorical", target=target, value=index, n_options=n_options
    )


def _elite(
    i: int, decisions: list[SamplerDecision], steps: tuple[str, ...] = ("A",)
) -> EliteSample:
    return EliteSample(
        evaluation_id=f"eval-{i}",
        evaluation_seq=i,
        pipeline_hash=f"hash-{i}",
        step_names=steps,
        decisions=tuple(decisions),
    )


def _learn(model: ProbabilityModel, elites: list[EliteSample], alpha: float) -> None:
    batch = pool_elites(elites)
    ensure_targets(model, batch)
    apply_generation_update(model, batch, alpha=alpha)


# ---- Equivalence with AutoGOAL (floors disabled) -------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.3, 1.0])
def test_categorical_blend_matches_autogoal_distribution_param(alpha: float) -> None:
    rng = random.Random(7)
    ours = [1.0, 1.0, 1.0, 1.0]
    reference = list(ours)
    for _ in range(40):
        picks = [rng.choice([0, 0, 1, 3]) for _ in range(rng.randint(1, 5))]
        counts = [picks.count(i) for i in range(4)]
        ours = blend_categorical(ours, counts, alpha=alpha, floor=0.0)
        reference = _autogoal_distribution(reference, picks, alpha)
        assert max(abs(a - b) for a, b in zip(ours, reference)) < 1e-12


@pytest.mark.parametrize("alpha", [0.05, 0.3, 1.0])
def test_boolean_and_numeric_match_autogoal_weight_and_mean_dev(alpha: float) -> None:
    rng = random.Random(11)
    p_ours = p_ref = 0.5
    mean_ours = mean_ref = 5.0
    dev_ours = dev_ref = 10.0 / 6.0
    for _ in range(40):
        flags = [rng.random() < 0.8 for _ in range(rng.randint(1, 5))]
        values = [rng.uniform(6.0, 8.0) for _ in range(rng.randint(2, 5))]
        p_ours = ema_boolean(p_ours, flags, alpha=alpha, floor=0.0)
        p_ref = _autogoal_weight(p_ref, flags, alpha)
        mean_ours, dev_ours = ema_numeric(
            mean_ours, dev_ours, values, alpha=alpha, dev_floor=0.0
        )
        mean_ref, dev_ref = _autogoal_mean_dev(mean_ref, dev_ref, values, alpha)
        assert abs(p_ours - p_ref) < 1e-12
        assert abs(mean_ours - mean_ref) < 1e-12
        assert abs(dev_ours - dev_ref) < 1e-12


def test_structure_weights_are_additive_like_autogoal_unnormalized_weights() -> None:
    model = ProbabilityModel()
    alpha, generations = 0.3, 5
    elites = [
        _elite(0, [], ("A", "B")),
        _elite(1, [], ("A",)),
        _elite(2, [], ("A", "B")),
    ]
    for _ in range(generations):
        _learn(model, elites, alpha)

    def w(name: str) -> float | None:
        return model.get_pipe_node_weight(name)

    assert w("A") == pytest.approx(1.0 + alpha * 3 * generations)
    assert w("B") == pytest.approx(1.0 + alpha * 2 * generations)
    # AutoGOAL learns the End option like any other: one occurrence per pipeline.
    assert w(PIPE_SENTINEL_END) == pytest.approx(1.0 + alpha * 3 * generations)
    delta = model.get_pipe_transition_delta
    assert delta(PIPE_SENTINEL_START, "A") == pytest.approx(
        1.0 + alpha * 3 * generations
    )
    assert delta("A", "B") == pytest.approx(1.0 + alpha * 2 * generations)
    assert delta("A", PIPE_SENTINEL_END) == pytest.approx(1.0 + alpha * generations)
    assert delta("B", PIPE_SENTINEL_END) == pytest.approx(1.0 + alpha * 2 * generations)


# ---- Invariants ---------------------------------------------------------------------


def _random_elites(rng: random.Random, count: int) -> list[EliteSample]:
    elites = []
    for i in range(count):
        decisions = [
            _cat("C", rng.randrange(3), 3),
            SamplerDecision(method="boolean", target="B", value=rng.random() < 0.5),
            _num("discrete", "K", rng.randint(1, 20), 1.0, 20.0),
            _num("continuous", "X", rng.uniform(0.0, 1.0), 0.0, 1.0),
        ]
        if rng.random() < 0.5:
            decisions.append(_cat("C", rng.randrange(3), 3))  # handle sampled twice
        steps = ("A", "B") if rng.random() < 0.5 else ("A",)
        elites.append(_elite(i, decisions, steps))
    return elites


def test_generation_update_is_invariant_to_elite_order() -> None:
    elites = _random_elites(random.Random(3), 4)
    outcomes = []
    for permutation in itertools.permutations(elites):
        model = ProbabilityModel()
        _learn(model, list(permutation), 0.3)
        outcomes.append(model)
    assert all(model == outcomes[0] for model in outcomes)


def test_repeated_unanimous_elites_never_collapse_any_distribution() -> None:
    model = ProbabilityModel()
    elite = _elite(
        0,
        [
            SamplerDecision(method="boolean", target="B", value=True),
            _num("discrete", "K", 6, 1.0, 20.0),
            _num("continuous", "X", 0.25, 0.0, 1.0),
            _cat("C", 0, 3),
        ],
    )
    for _ in range(300):
        _learn(model, [elite, elite, elite, elite], 1.0)

    assert model.get_boolean("B") == pytest.approx(1.0 - BOOLEAN_FLOOR)
    k = model.get_numeric("K")
    x = model.get_numeric("X")
    assert k is not None and x is not None
    assert k.mean == pytest.approx(6.0)
    assert k.dev == pytest.approx(DISCRETE_DEV_FLOOR)
    assert x.dev == pytest.approx(NUMERIC_DEV_FLOOR_RATIO * 1.0)
    weights = model.get_categorical("C", n_options=3)
    assert weights is not None
    assert sum(weights) == pytest.approx(1.0)
    assert min(weights) == pytest.approx(CATEGORICAL_FLOOR_RATIO / 3)


def test_single_observation_moves_mean_but_keeps_dev() -> None:
    model = ProbabilityModel()
    model.ensure_numeric("X", mean=0.5, dev=0.2)
    _learn(model, [_elite(0, [_num("continuous", "X", 0.9, 0.0, 1.0)])], 0.3)
    params = model.get_numeric("X")
    assert params is not None
    assert params.mean == pytest.approx(0.7 * 0.5 + 0.3 * 0.9)
    assert params.dev == pytest.approx(0.2)


def test_missing_base_entries_start_from_declared_prior_not_elite_value() -> None:
    model = ProbabilityModel()
    _learn(
        model,
        [
            _elite(0, [_num("continuous", "X", 9.0, 0.0, 12.0)]),
            _elite(1, [_num("continuous", "X", 9.0, 0.0, 12.0)]),
        ],
        0.3,
    )
    params = model.get_numeric("X")
    assert params is not None
    # Prior mean 6, dev 12/6 = 2; both elites at 9 -> stdev 0.
    assert params.mean == pytest.approx(0.7 * 6.0 + 0.3 * 9.0)
    assert params.dev == pytest.approx(0.7 * 2.0)


def test_failed_or_unselected_pipelines_and_single_option_choices_are_ignored() -> None:
    batch = pool_elites([_elite(0, [_cat("ONLY", 0, 1)])])
    assert batch.categorical == {}
    model = ProbabilityModel()
    ensure_targets(model, batch)
    assert model.get_categorical("ONLY", n_options=1) is None


def test_apply_requires_ensured_targets_and_valid_alpha() -> None:
    batch = pool_elites([_elite(0, [_cat("C", 1, 2)])])
    with pytest.raises(KeyError):
        apply_generation_update(ProbabilityModel(), batch, alpha=0.3)
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            validate_learning_factor(bad)
    with pytest.raises(ValueError):
        PGESearch(learning_factor=1.5)


def test_zero_learning_factor_is_an_identity_update() -> None:
    elites = _random_elites(random.Random(5), 4)
    model = ProbabilityModel()
    batch = pool_elites(elites)
    ensure_targets(model, batch)
    before = model.clone()
    apply_generation_update(model, batch, alpha=0.0)
    assert model == before


def test_pooling_rejects_inconsistent_domains_and_bounds_are_mandatory() -> None:
    with pytest.raises(ValueError, match="n_options"):
        pool_elites([_elite(0, [_cat("C", 0, 2)]), _elite(1, [_cat("C", 0, 3)])])
    with pytest.raises(ValueError, match="numeric domain"):
        pool_elites(
            [
                _elite(0, [_num("continuous", "X", 0.5, 0.0, 1.0)]),
                _elite(1, [_num("continuous", "X", 0.5, 0.0, 2.0)]),
            ]
        )
    with pytest.raises(ValueError, match="declared"):
        SamplerDecision(method="continuous", target="X", value=0.5)
    with pytest.raises(ValueError, match="Only numeric"):
        SamplerDecision(method="boolean", target="B", value=True, low=0.0, high=1.0)


@pytest.mark.parametrize("seed", range(20))
def test_floored_simplex_is_a_valid_idempotent_projection(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(2, 8)
    raw = [rng.random() ** 4 for _ in range(n)]
    probs = [x / sum(raw) for x in raw]
    floor = CATEGORICAL_FLOOR_RATIO / n
    projected = floored_simplex(probs, floor)
    assert sum(projected) == pytest.approx(1.0)
    assert min(projected) >= floor - 1e-15
    assert floored_simplex(projected, floor) == pytest.approx(projected, abs=1e-15)
    free = [i for i in range(n) if projected[i] > floor + 1e-12]
    for i, j in itertools.combinations(free, 2):  # ratios of unfloored entries kept
        assert projected[i] / projected[j] == pytest.approx(probs[i] / probs[j])


# ---- Sampler contract -----------------------------------------------------------------


def test_sampler_records_declared_bounds_under_clamp_and_uniform_overlays() -> None:
    model = ProbabilityModel()
    model.set_numeric_clamp("K", min=5.0, max=8.0)
    model.set_numeric_clamp("X", min=0.2, max=0.4)
    model.set_numeric_uniform("U", min=0.1, max=0.3)
    sampler = ModelSampler(model=model, random_state=0)
    sampler.discrete(1, 20, handle="K")
    sampler.continuous(0.0, 1.0, handle="X")
    sampler.continuous(0.0, 1.0, handle="U")
    bounds = {d.target: (d.low, d.high) for d in sampler.decisions}
    assert bounds == {"K": (1.0, 20.0), "X": (0.0, 1.0), "U": (0.0, 1.0)}


def test_discrete_sampling_rounds_instead_of_truncating() -> None:
    model = ProbabilityModel()
    model.set_numeric("K", mean=3.0, dev=0.5)
    sampler = ModelSampler(model=model, random_state=1)
    draws = [sampler.discrete(0, 10, handle="K") for _ in range(4000)]
    assert statistics.fmean(draws) == pytest.approx(3.0, abs=0.05)
    model.set_numeric("P", mean=6.9, dev=0.0)
    assert sampler.discrete(0, 10, handle="P") == 7


# ---- Observability ---------------------------------------------------------------------


def test_generation_records_carry_contributors_and_roundtrip_through_ui_readers() -> (
    None
):
    elites = [
        _elite(
            0,
            [
                _cat("C", 0, 2),
                SamplerDecision(method="boolean", target="B", value=True),
            ],
        ),
        _elite(1, [_cat("C", 1, 2)], ("A", "B")),
    ]
    model = ProbabilityModel()
    batch = pool_elites(elites)
    ensure_targets(model, batch)
    events = generation_update_events(batch, elites, option_labels={("C", 1): "good"})
    before = [capture_update_state(model, ev.event) for ev in events]
    apply_generation_update(model, batch, alpha=0.3)
    records = [
        build_model_update_record(
            run_id="run",
            generation=0,
            source="base_no_hyperpriors",
            reward=1.0,
            event=ev.event,
            mode="full",
            before=b,
            after=capture_update_state(model, ev.event),
            contributors=ev.contributors,
            n_observations=ev.n_observations,
        )
        for ev, b in zip(events, before, strict=True)
    ]
    categorical = [r for r in records if r.method == "categorical"]
    assert sorted(int(r.value) for r in categorical) == [0, 1]
    good = next(r for r in categorical if r.value == 1)
    assert good.option_label == "good"
    assert [c.evaluation_id for c in good.contributors] == ["eval-1"]
    # Both options were chosen once: their probabilities do not move.
    assert all(abs(float(r.delta["chosen_probability"])) < 1e-12 for r in categorical)
    end_node = next(
        r for r in records if r.method == "pipe_node" and r.target == PIPE_SENTINEL_END
    )
    assert end_node.n_observations == 2

    rows = []
    for record in records:
        payload = record.to_dict()
        assert payload["evaluation_id"] is None and payload["pipeline_hash"] is None
        assert ModelUpdateRecord.from_dict(payload) == record
        row = _parse_model_update_history_row(payload)
        assert row is not None
        rows.append(row)
    edges, _labels, meta = _build_explored_edges(
        update_rows=rows,
        sampled_pipeline_json_by_hash={},
    )
    assert edges == {}
    assert meta["evaluations_total"] == 2  # the two contributing elites


def test_record_identity_must_be_evaluation_or_contributors() -> None:
    elites = [_elite(0, [SamplerDecision(method="boolean", target="B", value=True)])]
    batch = pool_elites(elites)
    model = ProbabilityModel()
    ensure_targets(model, batch)
    generation_event = generation_update_events(batch, elites)[-1]
    state = capture_update_state(model, generation_event.event)
    common = dict(
        run_id="run",
        generation=0,
        source="s",
        reward=1.0,
        event=generation_event.event,
        mode="compact",
        before=state,
        after=state,
    )
    with pytest.raises(ValueError, match="evaluation_id"):
        build_model_update_record(**common)
    with pytest.raises(ValueError, match="contributors"):
        build_model_update_record(
            **common,
            evaluation_id="eval-0",
            pipeline_hash="hash-0",
            contributors=generation_event.contributors,
        )


# ---- PGESearch integration --------------------------------------------------------------


class X(SemanticType):
    pass


class Y(SemanticType):
    pass


class Knobs(AlgorithmBase):
    def __init__(
        self,
        *,
        mode: CategoricalValue("bad", "good") = "bad",
        flag: BooleanValue() = False,
        k: DiscreteValue(1, 20) = 1,
        lr: ContinuousValue(0.0, 1.0) = 0.5,
    ) -> None:
        self.mode = str(mode)
        self.flag = bool(flag)
        self.k = int(k)
        self.lr = float(lr)

    def run(self, x: X) -> Y:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _DummyRef(DataSourceRef):
    def load(self) -> object:
        raise RuntimeError("Dummy evaluator never loads data.")


class _KnobsEvaluator(Evaluator):
    def __init__(self, *, fail_all: bool = False) -> None:
        self.fail_all = fail_all

    def evaluate(
        self,
        pipeline: Pipeline,
        data: object,
        *,
        objectives: list[str],
        observables: list[str] | None = None,
        evaluation_seq: int | None = None,
    ) -> EvaluationResult:
        _ = data, objectives, observables, evaluation_seq
        step = pipeline.steps[0]
        assert isinstance(step, Knobs)
        if self.fail_all:
            return EvaluationFailure(
                evaluation_id=uuid.uuid4().hex,
                status=ExecutionStatus.ERROR,
                error_message="boom",
            )
        score = (
            (step.mode == "good")
            + float(step.flag)
            - abs(step.k - 12) / 20.0
            - abs(step.lr - 0.7)
        )
        return EvaluationSuccess(
            evaluation_id=uuid.uuid4().hex,
            fitness=(float(score),),
            observables={},
            training_time_ms=0.0,
            inference_time_ms=0.0,
            peak_memory_bytes=None,
        )


def _knobs_state(run_id: str) -> SearchState:
    graph = build_prefix_graph(
        algorithms=[Knobs], input_types=[X], output_type=Y, include_target=False
    )
    return SearchState(
        run_id=run_id,
        graph=graph,
        data_ref=_DummyRef(),
        objectives=(MetricSpec(name="acc", module="x", maximize=True, signature={}),),
        observables=(),
        maximize=(True,),
        base_model=ProbabilityModel(),
        hyperpriors_config=HyperpriorsConfig(),
        hyperpriors_generator=None,
        artifacts_root=Path("/tmp/hypergoal-tests/search/test_generation_learning")
        / run_id,
    )


def test_pge_updates_base_model_in_place_each_generation() -> None:
    initial = _knobs_state("in-place")
    search = PGESearch(
        population_size=10,
        selection_ratio=0.2,
        epsilon_greed=0.0,
        random_state=0,
    )
    final = search.run_state(initial, _KnobsEvaluator(), max_generations=2)

    assert final.base_model is initial.base_model
    assert initial.base_model.get_boolean("Knobs_flag") is not None


def test_pge_learning_concentrates_without_collapsing_after_one_generation() -> None:
    search = PGESearch(
        population_size=20,
        selection_ratio=0.2,
        epsilon_greed=0.0,
        learning_factor=1.0,  # booleans and numeric means move fully to the elite values
        random_state=0,
    )
    final = search.run_state(
        _knobs_state("no-collapse"), _KnobsEvaluator(), max_generations=1
    )
    model = final.base_model
    p_flag = model.get_boolean("Knobs_flag")
    k = model.get_numeric("Knobs_k")
    lr = model.get_numeric("Knobs_lr")
    assert p_flag is not None and BOOLEAN_FLOOR <= p_flag <= 1.0 - BOOLEAN_FLOOR
    assert k is not None and k.dev >= DISCRETE_DEV_FLOOR
    assert lr is not None and lr.dev >= NUMERIC_DEV_FLOOR_RATIO
    mode = model.get_categorical("Knobs_mode", n_options=2)
    assert mode is not None and mode[1] > mode[0]


def test_pge_learning_skips_generations_without_successful_elites() -> None:
    search = PGESearch(population_size=6, epsilon_greed=0.0, random_state=0)
    state = _knobs_state("all-fail")
    final = search.run_state(state, _KnobsEvaluator(fail_all=True), max_generations=1)
    assert final.base_model.get_pipe_node_weight("Knobs") == pytest.approx(1.0)
    assert final.base_model.get_boolean("Knobs_flag") == pytest.approx(0.5)


def test_partial_generations_select_the_same_fraction_as_autogoal() -> None:
    search = PGESearch(population_size=20, selection_ratio=0.2, random_state=0)
    assert search._selection_size(20) == 4
    assert search._selection_size(10) == 2
    assert search._selection_size(4) == 0  # int(0.2 * 4): too few to select from
    tiny = PGESearch(population_size=2, selection_ratio=0.2, random_state=0)
    assert tiny._selection_size(2) == 1  # a full population always selects k >= 1


def test_pge_does_not_learn_when_a_cut_short_generation_has_no_elite_share() -> None:
    search = PGESearch(population_size=8, epsilon_greed=0.0, random_state=0)
    final = search.run_state(
        _knobs_state("truncated"),
        _KnobsEvaluator(),
        max_generations=3,
        max_evaluations=4,  # int(0.2 * 4) == 0 elites
    )
    assert final.base_model.get_pipe_node_weight("Knobs") == pytest.approx(1.0)
    assert search.last_termination_reason == "max_evaluations_reached"


def test_small_discrete_domains_start_at_the_floor_and_never_widen() -> None:
    model = ProbabilityModel()
    sampler = ModelSampler(model=model, random_state=0)
    sampler.discrete(1, 3, handle="K")
    prior = model.get_numeric("K")
    assert prior is not None and prior.dev == pytest.approx(DISCRETE_DEV_FLOOR)
    elites = [_elite(i, [_num("discrete", "K", 2, 1.0, 3.0)]) for i in range(4)]
    for _ in range(5):
        before = model.get_numeric("K")
        _learn(model, elites, 0.3)
        after = model.get_numeric("K")
        assert before is not None and after is not None
        assert after.dev <= before.dev
    fresh = ProbabilityModel()
    _learn(fresh, elites, 0.3)
    learned = fresh.get_numeric("K")
    assert learned is not None and learned.dev == pytest.approx(DISCRETE_DEV_FLOOR)


def test_zero_learning_factor_leaves_sub_floor_distributions_untouched() -> None:
    model = ProbabilityModel()
    model.set_categorical("C", weights=(0.999, 0.0005, 0.0005))
    elites = [_elite(0, [_cat("C", 1, 3)])]
    batch = pool_elites(elites)
    ensure_targets(model, batch)
    before = model.clone()
    apply_generation_update(model, batch, alpha=0.0)
    assert model == before


def test_search_metadata_records_learning_rule_and_rate() -> None:
    import dataclasses

    from hypergoal.api.automl import AutoML
    from hypergoal.api.runtime.factories import resolve_search_algorithm

    default_rate = next(
        f.default
        for f in dataclasses.fields(AutoML)
        if f.name == "default_learning_factor"
    )

    algorithm, metadata = resolve_search_algorithm(
        default_search_algorithm=None,
        default_population_size=20,
        default_selection_ratio=0.2,
        default_epsilon_greed=0.0,
        default_learning_factor=float(default_rate),
        default_model_update_capture_level="compact",
        default_model_update_summary_level="basic",
        default_model_update_top_contexts=5,
        default_search_observers=None,
        search_algorithm=None,
        population_size=None,
        selection_ratio=None,
        epsilon_greed=None,
        learning_factor=None,
        random_state=0,
        observers=None,
    )
    assert isinstance(algorithm, PGESearch)
    assert metadata["learning_rule"] == "generation_batch"
    assert metadata["learning_factor"] == pytest.approx(0.3)


def test_categorical_records_leave_option_catalog_for_the_session_surface() -> None:
    elites = [_elite(0, [_cat("C", 1, 3)])]
    batch = pool_elites(elites)
    events = generation_update_events(batch, elites, option_labels={("C", 1): "rbf"})
    categorical = [ev.event for ev in events if ev.event.method == "categorical"]
    assert [ev.option_label for ev in categorical] == ["rbf"]
    # A partial catalog (only elite-chosen labels) would block SearchSession from
    # attaching the full surface catalog, so none is emitted.
    assert all(ev.option_catalog is None for ev in categorical)


def test_explorer_rows_of_generation_updates_jump_to_the_first_contributor() -> None:
    from hypergoal.observability.search_runtime.reducer import (
        _history_row_evaluation_seq,
        _history_row_pipeline_hash,
    )

    elites = [
        _elite(3, [SamplerDecision(method="boolean", target="B", value=True)]),
        _elite(7, [SamplerDecision(method="boolean", target="B", value=False)]),
    ]
    batch = pool_elites(elites)
    model = ProbabilityModel()
    ensure_targets(model, batch)
    event = generation_update_events(batch, elites)[-1]
    state = capture_update_state(model, event.event)
    record = build_model_update_record(
        run_id="run",
        generation=0,
        source="base_no_hyperpriors",
        reward=1.0,
        event=event.event,
        mode="compact",
        before=state,
        after=state,
        contributors=event.contributors,
        n_observations=event.n_observations,
    )
    row = _parse_model_update_history_row(record.to_dict())
    assert row is not None
    assert row.contributor_seqs == (3, 7)
    assert _history_row_evaluation_seq(row) == 3
    assert _history_row_pipeline_hash(row) == "hash-3"
