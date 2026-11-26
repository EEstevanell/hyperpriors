from __future__ import annotations

import pytest

from hypergoal.core.grammar import (
    BooleanValue,
    CategoricalValue,
    ContinuousValue,
    DiscreteValue,
    Union,
    select_algorithm,
    generate_cfg,
)
from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.registry import register_algorithm
from hypergoal.core.registry._testing import clear_registry
from hypergoal.core.typesystem import SemanticType
from hypergoal.optimization.sampling.sampler import Sampler


class _CfgDemo:
    def __init__(
        self,
        x: DiscreteValue(1, 3),
        y: ContinuousValue(0.0, 1.0),
        flag: BooleanValue(),
        cat: CategoricalValue("a", "b"),
    ) -> None:
        self.x = int(x)
        self.y = float(y)
        self.flag = bool(flag)
        self.cat = str(cat)


def test_generate_cfg_samples_primitives() -> None:
    grammar = generate_cfg(_CfgDemo)
    obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)
    assert isinstance(obj, _CfgDemo)
    assert 1 <= obj.x <= 3
    assert 0.0 <= obj.y <= 1.0
    assert isinstance(obj.flag, bool)
    assert obj.cat in {"a", "b"}


class _A:
    def __init__(self) -> None:
        self.kind = "A"


class _B:
    def __init__(self) -> None:
        self.kind = "B"


class _UnionDemo:
    def __init__(self, inner: Union("Inner", _A, _B)) -> None:
        self.inner = inner


def test_generate_cfg_supports_union_inner_choice() -> None:
    grammar = generate_cfg(_UnionDemo, registry=[_A, _B])
    obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)
    assert isinstance(obj, _UnionDemo)
    assert isinstance(obj.inner, (_A, _B))


class _AlgX(SemanticType):
    pass


class _AlgY(SemanticType):
    pass


class _AlgZ(SemanticType):
    pass


class _GoodInner(AlgorithmBase):
    def run(self, x: _AlgX) -> _AlgZ:
        raise NotImplementedError


class _OtherInner(AlgorithmBase):
    def run(self, x: _AlgX) -> _AlgZ:
        raise NotImplementedError


class _BadInner(AlgorithmBase):
    def run(self, x: _AlgZ) -> _AlgZ:
        raise NotImplementedError


class _SelectorDemo(AlgorithmBase):
    def __init__(
        self,
        inner: select_algorithm(_AlgX, _AlgZ, include=["good"], exceptions=["other"]),
    ) -> None:
        self.inner = inner

    def run(self, x: _AlgX) -> _AlgY:
        raise NotImplementedError


def test_generate_cfg_supports_algorithm_selector_filters() -> None:
    grammar = generate_cfg(
        _SelectorDemo,
        registry=[_GoodInner, _OtherInner, _BadInner],
    )
    obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)
    assert isinstance(obj, _SelectorDemo)
    assert isinstance(obj.inner, _GoodInner)


class _NoMatchSelectorDemo(AlgorithmBase):
    def __init__(
        self, inner: select_algorithm(_AlgX, _AlgZ, include=["missing"])
    ) -> None:
        self.inner = inner

    def run(self, x: _AlgX) -> _AlgY:
        raise NotImplementedError


def test_generate_cfg_algorithm_selector_fails_when_no_compatible_option() -> None:
    with pytest.raises(
        ValueError, match="Cannot find compatible algorithm for selector"
    ):
        _ = generate_cfg(
            _NoMatchSelectorDemo,
            registry=[_GoodInner, _OtherInner, _BadInner],
        )


def test_generate_cfg_supports_algorithm_selector_tag_filters() -> None:
    clear_registry()
    try:

        @register_algorithm(tags=["selector-good", "family-a"])
        class _TaggedGoodInner(AlgorithmBase):
            def run(self, x: _AlgX) -> _AlgZ:
                raise NotImplementedError

        @register_algorithm(tags=["selector-other", "family-b"])
        class _TaggedOtherInner(AlgorithmBase):
            def run(self, x: _AlgX) -> _AlgZ:
                raise NotImplementedError

        class _TagSelectorDemo(AlgorithmBase):
            def __init__(
                self,
                inner: select_algorithm(
                    _AlgX,
                    _AlgZ,
                    include_tags=["selector-good"],
                    exclude_tags=["selector-other"],
                ),
            ) -> None:
                self.inner = inner

            def run(self, x: _AlgX) -> _AlgY:
                raise NotImplementedError

        grammar = generate_cfg(
            _TagSelectorDemo,
            registry=[_TaggedGoodInner, _TaggedOtherInner],
        )
        obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)
        assert isinstance(obj, _TagSelectorDemo)
        assert isinstance(obj.inner, _TaggedGoodInner)
    finally:
        clear_registry()
