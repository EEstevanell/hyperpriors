from collections.abc import Iterator

import pytest


@pytest.fixture()
def clean_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    yield
    clear_registry()


@pytest.fixture()
def isolated_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry.registry import _ALIASES, _REGISTRY

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)


def test_register_algorithm_decorator_registers_and_preserves_metadata(
    clean_registry,
) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import get_registry, register_algorithm
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm(description="demo", tags=["a", "b"])
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    reg = get_registry()
    assert "A" in reg
    entry = reg["A"]
    assert entry.cls is A
    assert entry.name == "A"
    assert entry.description == "demo"
    assert entry.tags == frozenset({"a", "b"})


def test_get_registry_returns_copy(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import get_registry, register_algorithm
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm()
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    reg1 = get_registry()
    reg1.clear()
    reg2 = get_registry()
    assert "A" in reg2


def test_duplicate_registration_fails(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import register_algorithm
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm()
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    with pytest.raises(ValueError, match="already registered") as exc:
        # Create a second class with the same `__name__` ("A") without shadowing the
        # first one in this scope (helps static analyzers).
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

        duplicate = type(
            "A",
            (AlgorithmBase,),
            {"run": run, "__module__": "hypergoal.tests.core.registry.duplicate_mod"},
        )
        register_algorithm()(duplicate)
    msg = str(exc.value)
    assert f"Existing: {A.__module__}.{A.__qualname__}" in msg
    assert "Attempted: hypergoal.tests.core.registry.duplicate_mod.A" in msg


def test_reserved_algorithm_names_are_rejected(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import register_algorithm
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    def run(self, X: MatrixContinuousDense) -> VectorCategorical:
        raise NotImplementedError

    reserved = type(
        "__START__",
        (AlgorithmBase,),
        {"run": run, "__module__": "hypergoal.tests.core.registry.reserved_mod"},
    )
    with pytest.raises(ValueError, match="reserved"):
        register_algorithm()(reserved)


def test_get_algorithms_and_get_algorithm(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import (
        get_algorithm,
        get_algorithms,
        register_algorithm,
        register_algorithm_alias,
    )
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm()
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    algs = get_algorithms()
    assert A in algs
    assert get_algorithm("A") is A
    register_algorithm_alias("LegacyA", "A")
    assert get_algorithm("LegacyA") is A
    assert get_algorithm("DOES_NOT_EXIST") is None


def test_register_algorithm_alias_rejects_conflicting_target(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import register_algorithm, register_algorithm_alias
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm()
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    @register_algorithm()
    class B(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    register_algorithm_alias("Legacy", "A")
    with pytest.raises(ValueError, match="already points"):
        register_algorithm_alias("Legacy", "B")


def test_filter_algorithms_by_tags(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import filter_algorithms, register_algorithm
    from hypergoal.types import MatrixContinuousDense, VectorCategorical

    @register_algorithm(tags=["classifier", "sklearn"])
    class A(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    @register_algorithm(tags=["transformer", "sklearn"])
    class B(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> MatrixContinuousDense:
            raise NotImplementedError

    assert filter_algorithms(tags={"sklearn"}) == [A, B]
    assert filter_algorithms(tags={"classifier"}) == [A]
    assert filter_algorithms(tags={"classifier", "sklearn"}) == [A]


def test_filter_algorithms_by_io_types(clean_registry) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.registry import filter_algorithms, register_algorithm
    from hypergoal.types import (
        MatrixContinuous,
        MatrixContinuousDense,
        VectorCategorical,
    )

    @register_algorithm()
    class NeedsDense(AlgorithmBase):
        def run(self, X: MatrixContinuousDense) -> VectorCategorical:
            raise NotImplementedError

    @register_algorithm()
    class NeedsGeneral(AlgorithmBase):
        def run(self, X: MatrixContinuous) -> VectorCategorical:
            raise NotImplementedError

    # Input filter uses `is_compatible_with([input_type])`, so general accepts dense.
    assert filter_algorithms(input_type=MatrixContinuousDense) == [
        NeedsDense,
        NeedsGeneral,
    ]

    # Output filter uses issubclass on output type.
    assert filter_algorithms(output_type=VectorCategorical) == [
        NeedsDense,
        NeedsGeneral,
    ]


def test_build_search_registry_manifest_captures_reachable_nested_algorithms(
    isolated_registry,
) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar.cfg import select_algorithm
    from hypergoal.core.registry import register_algorithm
    from hypergoal.core.registry.search_registry_manifest import (
        build_search_registry_manifest,
    )

    class _X:
        pass

    class _Y:
        pass

    def _run(self, x: _X) -> _Y:
        raise NotImplementedError

    inner_classes: list[type[AlgorithmBase]] = []
    for index in range(3):
        inner = type(
            f"Inner{index}",
            (AlgorithmBase,),
            {
                "__module__": "hypergoal.tests.core.registry.test_manifest",
                "run": _run,
            },
        )
        register_algorithm(tags=["inner"])(inner)
        inner_classes.append(inner)

    @register_algorithm(tags=["outer"])
    class Outer(AlgorithmBase):
        def __init__(self, inner: select_algorithm(_X, _Y, include_tags=["inner"])) -> None:
            self.inner = inner

        def run(self, x: _X) -> _Y:
            raise NotImplementedError

    manifest = build_search_registry_manifest(top_level_algorithms=(Outer,))
    lookup = manifest.algorithm_lookup()

    assert manifest.top_level_algorithm_ids == ("Outer",)
    assert set(lookup.keys()) == {"Outer", "Inner0", "Inner1", "Inner2"}
    assert lookup["Outer"].roles == ("top_level",)
    assert lookup["Outer"].min_selector_depth == 0
    for name in ("Inner0", "Inner1", "Inner2"):
        assert lookup[name].roles == ("nested",)
        assert lookup[name].min_selector_depth == 1
    assert {
        (binding.owner_algorithm_id, binding.selector_target, binding.selected_algorithm_id)
        for binding in manifest.selector_bindings
    } == {
        ("Outer", "Outer_inner", "Inner0"),
        ("Outer", "Outer_inner", "Inner1"),
        ("Outer", "Outer_inner", "Inner2"),
    }
