import importlib

import pytest


def test_metric_decorator_registers_and_attaches_spec() -> None:
    from hypergoal.core.typesystem import SemanticType
    from hypergoal.metrics import METRIC_REGISTRY, MetricResolver, metric

    class X(SemanticType):
        pass

    @metric(maximize=True)
    def toy_accuracy(y_true: X, y_pred: X) -> float:
        return 1.0

    spec = getattr(toy_accuracy, "_metric_spec")
    assert spec.name == "toy_accuracy"
    assert spec.module == toy_accuracy.__module__
    assert METRIC_REGISTRY.get("toy_accuracy") is not None

    resolved = MetricResolver().resolve("toy_accuracy")
    assert resolved.name == "toy_accuracy"


def test_metric_spec_resolve_imports_by_module_and_name() -> None:
    from hypergoal.core.typesystem import SemanticType
    from hypergoal.metrics import MetricResolver, metric

    class X(SemanticType):
        pass

    @metric(maximize=True)
    def toy_metric_resolve(y_true: X, y_pred: X) -> float:
        return 0.0

    # Ensure the function is import-resolvable by module+name (worker contract).
    globals()["toy_metric_resolve"] = toy_metric_resolve

    spec = MetricResolver().resolve(toy_metric_resolve)
    fn = spec.resolve()
    assert fn is toy_metric_resolve


def test_metric_disallows_main_module_functions() -> None:
    from hypergoal.core.typesystem import SemanticType
    from hypergoal.metrics import metric

    class X(SemanticType):
        pass

    def m(y_true: X, y_pred: X) -> float:
        return 0.0

    m.__module__ = "__main__"
    with pytest.raises(ValueError, match="__main__"):
        metric(maximize=True)(m)


def test_metric_requires_annotations_and_float_return() -> None:
    from hypergoal.metrics import metric

    def bad_no_return(x: int) -> None:
        return None

    with pytest.raises(ValueError, match="return float"):
        metric(maximize=True)(bad_no_return)  # type: ignore[arg-type]

    def bad_return(x: int) -> int:
        return 1

    with pytest.raises(ValueError, match="return float"):
        metric(maximize=True)(bad_return)  # type: ignore[arg-type]

    def bad_param(x) -> float:  # noqa: ANN001
        return 0.0

    with pytest.raises(ValueError, match="must be type-annotated"):
        metric(maximize=True)(bad_param)  # type: ignore[arg-type]


def test_metric_disallows_varargs() -> None:
    from hypergoal.metrics import metric

    def bad(*args: int) -> float:  # noqa: ANN002
        return 0.0

    with pytest.raises(ValueError, match="\\*args"):
        metric(maximize=True)(bad)  # type: ignore[arg-type]


def test_metric_resolver_unknown_metric_raises() -> None:
    from hypergoal.metrics import MetricResolver
    from hypergoal.metrics.exceptions import UnknownMetricError

    with pytest.raises(UnknownMetricError):
        MetricResolver().resolve("__does_not_exist__")


def test_metric_resolver_rejects_unregistered_callable() -> None:
    from hypergoal.metrics import MetricResolver
    from hypergoal.metrics.exceptions import UnregisteredMetricError

    def undecorated(x: int) -> float:
        return 0.0

    with pytest.raises(UnregisteredMetricError):
        MetricResolver().resolve(undecorated)


def test_metric_resolver_detects_registry_mismatch() -> None:
    from hypergoal.core.typesystem import SemanticType
    from hypergoal.metrics import METRIC_REGISTRY, MetricResolver, metric
    from hypergoal.metrics.exceptions import MetricMismatchError
    from hypergoal.metrics.spec import MetricSpec

    class X(SemanticType):
        pass

    @metric(maximize=True)
    def toy_metric_mismatch(y_true: X, y_pred: X) -> float:
        return 0.0

    spec = MetricResolver().resolve(toy_metric_mismatch)
    # Force a mismatch in the global registry (simulates corrupted state).
    METRIC_REGISTRY._metrics[spec.name] = MetricSpec(
        name=spec.name,
        module="some.other.module",
        maximize=spec.maximize,
        signature=spec.signature,
    )

    with pytest.raises(MetricMismatchError):
        MetricResolver().resolve(toy_metric_mismatch)


def test_validate_metric_satisfiable_uses_semantic_subtyping() -> None:
    from hypergoal.core.typesystem import SemanticType
    from hypergoal.metrics import validate_metric_satisfiable
    from hypergoal.metrics.exceptions import MetricTypeMismatchError
    from hypergoal.metrics.spec import MetricSpec

    class A(SemanticType):
        pass

    class B(A):
        pass

    spec = MetricSpec(
        name="toy_validate",
        module=__name__,
        maximize=True,
        signature={"x": A},
    )

    validate_metric_satisfiable(spec=spec, available_types={B})
    with pytest.raises(MetricTypeMismatchError):
        validate_metric_satisfiable(spec=spec, available_types=set())


def test_public_metrics_package_is_importable_without_sklearn() -> None:
    # Importing the public facade should not import sklearn at import time.
    mod = importlib.import_module("hypergoal.metrics")
    assert hasattr(mod, "MetricResolver")


def test_builtin_supervised_metrics_use_target_wrapper() -> None:
    from hypergoal.metrics import get_metric
    from hypergoal.types import Target, Vector, VectorContinuous

    acc = get_metric("accuracy")
    assert acc.signature["y_ref"] is Target[Vector]
    assert acc.signature["y_pred"] is Vector

    mse = get_metric("mse")
    assert mse.signature["y_ref"] is Target[VectorContinuous]
    assert mse.signature["y_pred"] is VectorContinuous


def test_target_types_are_not_satisfied_by_base_types_in_validation() -> None:
    from hypergoal.metrics import validate_metric_satisfiable
    from hypergoal.metrics.exceptions import MetricTypeMismatchError
    from hypergoal.metrics.spec import MetricSpec
    from hypergoal.types import Target, Vector, VectorCategorical

    spec = MetricSpec(
        name="toy_target_validation",
        module=__name__,
        maximize=True,
        signature={"y_ref": Target[Vector]},
    )

    # `VectorCategorical` is a `Vector`, but it must *not* satisfy `Target[Vector]`.
    with pytest.raises(MetricTypeMismatchError):
        validate_metric_satisfiable(spec=spec, available_types={VectorCategorical})
