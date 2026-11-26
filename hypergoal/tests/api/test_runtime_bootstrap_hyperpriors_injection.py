from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from hypergoal.api.runtime.bootstrap import build_search_state
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.data import ArrowDataSource
from hypergoal.core.data.schema import DataSchema, FieldSpec
from hypergoal.metrics.spec import MetricSpec
from hypergoal.optimization.hyperpriors.actions.types import ActionEnvelope
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.types import Vector


class _Algo(AlgorithmBase):
    def run(self, x: Vector) -> Vector:
        _ = x
        return [0.0]


@dataclass(frozen=True, slots=True)
class _StubHyperpriorsGenerator:
    def propose(
        self, *args: object, **kwargs: object
    ) -> ActionEnvelope:  # noqa: ARG002
        # This should never be called in these wiring tests.
        raise AssertionError("Stub generator should not be invoked.")


def _make_data() -> ArrowDataSource:
    schema = DataSchema(fields={"input": FieldSpec(name="input", semantic_type=Vector)})
    return ArrowDataSource.from_dict({"input": [[0.0]]}, schema=schema)


def _make_objectives() -> tuple[MetricSpec, ...]:
    return (MetricSpec(name="acc", module="x", maximize=True, signature={}),)


def test_build_search_state_rejects_generator_injection_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_save(self: ArrowDataSource, path: str | Path) -> None:  # noqa: ARG001
        raise AssertionError(
            "ArrowDataSource.save must not be called on invalid wiring."
        )

    monkeypatch.setattr(ArrowDataSource, "save", _fail_save)

    with pytest.raises(ValueError, match="hyperpriors_generator.*disabled"):
        _ = build_search_state(
            run_id="rid",
            run_root=tmp_path,
            algorithms=[_Algo],
            input_types=[Vector],
            output_type=Vector,
            data=_make_data(),
            objectives=_make_objectives(),
            observables=(),
            hyperpriors_config=HyperpriorsConfig(enabled=False),
            hyperpriors_generator=_StubHyperpriorsGenerator(),
        )


def test_build_search_state_sets_artifacts_root_even_when_hyperpriors_disabled(
    tmp_path: Path,
) -> None:
    state = build_search_state(
        run_id="rid",
        run_root=tmp_path,
        algorithms=[_Algo],
        input_types=[Vector],
        output_type=Vector,
        data=_make_data(),
        objectives=_make_objectives(),
        observables=(),
        hyperpriors_config=HyperpriorsConfig(enabled=False),
    )

    assert state.artifacts_root == tmp_path / "artifacts"
    assert state.hyperpriors_effective_builder is None


def test_build_search_state_rejects_generator_injection_with_conflicting_strategy_knobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_save(self: ArrowDataSource, path: str | Path) -> None:  # noqa: ARG001
        raise AssertionError(
            "ArrowDataSource.save must not be called on invalid wiring."
        )

    monkeypatch.setattr(ArrowDataSource, "save", _fail_save)

    with pytest.raises(ValueError, match="default Hyperpriors strategy knobs"):
        _ = build_search_state(
            run_id="rid",
            run_root=tmp_path,
            algorithms=[_Algo],
            input_types=[Vector],
            output_type=Vector,
            data=_make_data(),
            objectives=_make_objectives(),
            observables=(),
            hyperpriors_config=HyperpriorsConfig(
                enabled=True, strategy="single_chunk", backend="heuristic"
            ),
            hyperpriors_generator=_StubHyperpriorsGenerator(),
        )


def test_build_search_state_resolves_generator_once_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass(frozen=True, slots=True)
    class _ResolvedStub:
        def propose(
            self, *args: object, **kwargs: object
        ) -> ActionEnvelope:  # noqa: ARG002
            _ = args, kwargs
            raise AssertionError("Resolved stub should not be invoked.")

    marker = _ResolvedStub()

    def _fake_resolve_strategy(
        config: HyperpriorsConfig,
        *,
        llm_runtime_config: object | None = None,
        llm_executor: object | None = None,
        evaluation_timeout_s: float | None = None,
        evaluation_memory_limit_bytes: int | None = None,
        max_generations: int | None = None,
        search_timeout_s: float | None = None,
    ) -> _ResolvedStub:  # noqa: ARG001
        assert llm_runtime_config is None
        assert llm_executor is None
        return marker

    import hypergoal.optimization.hyperpriors.strategies as strategies

    monkeypatch.setattr(strategies, "resolve_strategy", _fake_resolve_strategy)

    state = build_search_state(
        run_id="rid",
        run_root=tmp_path,
        algorithms=[_Algo],
        input_types=[Vector],
        output_type=Vector,
        data=_make_data(),
        objectives=_make_objectives(),
        observables=(),
        hyperpriors_config=HyperpriorsConfig(enabled=True),
    )

    assert state.hyperpriors_generator is marker
    assert state.hyperpriors_effective_builder is not None
    assert state.artifacts_root == tmp_path / "artifacts"
