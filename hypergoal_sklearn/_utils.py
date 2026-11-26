"""Generation specs and discovery for `hypergoal_sklearn` wrappers."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import inspect
import math
import numbers
import re
from typing import Iterable, Literal, Protocol, Sequence, cast
import warnings

RunKind = Literal[
    "transformer_stateful",
    "classifier_stateful",
    "regressor_stateful",
    "cluster",
    "text_vectorizer_stateful",
]


class _ClassifierEstimator(Protocol):
    def fit(self, X, y) -> object: ...  # noqa: ANN001
    def predict(self, X) -> object: ...  # noqa: ANN001


class _TransformerEstimator(Protocol):
    def fit_transform(self, X) -> object: ...  # noqa: ANN001
    def transform(self, X) -> object: ...  # noqa: ANN001


class _RegressorEstimator(Protocol):
    def fit(self, X, y) -> object: ...  # noqa: ANN001
    def predict(self, X) -> object: ...  # noqa: ANN001


class _ClusterFitPredictEstimator(Protocol):
    def fit_predict(self, X) -> object: ...  # noqa: ANN001


class _ClusterPredictEstimator(Protocol):
    def fit(self, X) -> object: ...  # noqa: ANN001
    def predict(self, X) -> object: ...  # noqa: ANN001


class _TextVectorizerEstimator(Protocol):
    def transform(self, X) -> object: ...  # noqa: ANN001


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """A constructor parameter emitted into a generated wrapper."""

    name: str
    annotation: str
    default: str
    convert_with: str | None = None


@dataclass(frozen=True, slots=True)
class WrapperSpec:
    """A sklearn wrapper generation spec."""

    class_name: str
    sklearn_module: str
    sklearn_class: str
    run_kind: RunKind
    description: str
    tags: tuple[str, ...]
    output_type: str | None = None
    params: tuple[ParamSpec, ...] = ()


def canonical_wrapper_class_name(*, sklearn_class: str, run_kind: RunKind) -> str:
    """Return canonical wrapper class name for sklearn contrib generation."""

    return sklearn_class


CURATED_WRAPPERS: tuple[WrapperSpec, ...] = ()

DEFAULT_DISCOVERY_MODULE_PREFIXES: tuple[str, ...] = (
    "sklearn.cluster",
    "sklearn.compose",
    "sklearn.covariance",
    "sklearn.cross_decomposition",
    "sklearn.discriminant_analysis",
    "sklearn.dummy",
    "sklearn.ensemble",
    "sklearn.feature_extraction",
    "sklearn.preprocessing",
    "sklearn.decomposition",
    "sklearn.feature_selection",
    "sklearn.gaussian_process",
    "sklearn.impute",
    "sklearn.isotonic",
    "sklearn.kernel_approximation",
    "sklearn.kernel_ridge",
    "sklearn.linear_model",
    "sklearn.manifold",
    "sklearn.mixture",
    "sklearn.naive_bayes",
    "sklearn.neighbors",
    "sklearn.neural_network",
    "sklearn.random_projection",
    "sklearn.semi_supervised",
    "sklearn.svm",
    "sklearn.tree",
)

DEFAULT_DISCOVERY_EXCLUDED_ESTIMATOR_NAMES: frozenset[str] = frozenset(
    {
        "CalibratedClassifierCV",
        "ClassifierChain",
        "ColumnTransformer",
        "DictVectorizer",
        "FeatureUnion",
        "GridSearchCV",
        "MultiOutputClassifier",
        "MultiOutputRegressor",
        "OneVsOneClassifier",
        "OneVsRestClassifier",
        "OutputCodeClassifier",
        "Pipeline",
        "QuadraticDiscriminantAnalysis",
        "RegressorChain",
        "RFECV",
        "RFE",
        "StackingClassifier",
        "StackingRegressor",
        "VotingClassifier",
        "VotingRegressor",
    }
)

DEFAULT_DISCOVERY_EXCLUDED_PARAMETER_NAMES: frozenset[str] = frozenset(
    {
        "class_weight",
        "copy",
        "copy_X",
        "copy_x",
        "n_init",
        "n_jobs",
        "random_state",
        "verbose",
        "warm_start",
    }
)

_MAX_DISCOVERED_PARAMS_PER_WRAPPER = 12
_MAX_CATEGORICAL_OPTIONS_PER_PARAM = 8

_DOC_OPTION_SKIP_VALUES: frozenset[str] = frozenset(
    {
        "auto_deprecated",
        "deprecated",
        "precomputed",
        "warn",
    }
)

_DOC_PARAMETER_HEADER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*:")
_DOC_BRACED_OPTIONS_PATTERN = re.compile(r"\{([^{}]+)\}")
_DOC_QUOTED_OPTIONS_PATTERN = re.compile(r"""(['"])([^'"]+)\1""")
_VALID_CATEGORICAL_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_.+\-]+$")
_DOC_NUMERIC_RANGE_PATTERN = re.compile(
    r"(?i)(?:range|between)\s*[\[\(]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
)
_DOC_MIN_BOUND_PATTERN = re.compile(
    r"(?i)(?:>=|greater than or equal to|at least)\s*(-?\d+(?:\.\d+)?)"
)
_DOC_MAX_BOUND_PATTERN = re.compile(
    r"(?i)(?:<=|less than or equal to|at most)\s*(-?\d+(?:\.\d+)?)"
)

_DISCOVERY_PARAM_OVERRIDES: dict[str, dict[str, ParamSpec | None]] = {
    "BaggingClassifier": {
        # Keep the existing search surface stable.
        "max_samples": None,
    },
    "BaggingRegressor": {
        # Keep the existing search surface stable.
        "max_samples": None,
    },
    "LogisticRegression": {
        # Keep solver-compatible penalties by default.
        "penalty": ParamSpec(
            name="penalty",
            annotation='CategoricalValue("l2", None)',
            default='"l2"',
        ),
        # Preserve the existing generated wrapper surface.
        "l1_ratio": ParamSpec(
            name="l1_ratio",
            annotation="ContinuousValue(1e-06, 1.0)",
            default="0.0",
            convert_with="float",
        ),
        "intercept_scaling": None,
        "solver": None,
        "max_iter": None,
        "multi_class": None,
    },
    "PCA": {
        # Mixed int/float/string domains are unsafe to infer; keep robust options.
        "n_components": ParamSpec(
            name="n_components",
            annotation='CategoricalValue("mle", None)',
            default="None",
        ),
        # Keep sklearn default to avoid invalid sampled values in pipeline search.
        "iterated_power": None,
        # Keep scope stable when iterated_power is removed from tunable params.
        "power_iteration_normalizer": None,
    },
    "Ridge": {
        # Default is `None` and doc parsing can misclassify this as categorical text.
        "max_iter": None,
    },
    "CountVectorizer": {
        # Avoid runtime-invalid options for raw text pipeline execution.
        "input": None,
        "tokenizer": None,
        "token_pattern": None,
        "stop_words": ParamSpec(
            name="stop_words",
            annotation='CategoricalValue("english", None)',
            default="None",
        ),
        "ngram_range": ParamSpec(
            name="ngram_range",
            annotation='CategoricalValue("unigram", "bigram", "trigram")',
            default='"unigram"',
            convert_with="ngram_range_from_label",
        ),
        "min_df": ParamSpec(
            name="min_df",
            annotation="ContinuousValue(0.0, 0.05)",
            default="0.0",
            convert_with="float",
        ),
        "max_features": ParamSpec(
            name="max_features",
            annotation="DiscreteValue(5000, 100000)",
            default="None",
            convert_with=None,
        ),
    },
    "HashingVectorizer": {
        # Avoid runtime-invalid options for raw text pipeline execution.
        "input": None,
        "tokenizer": None,
        "token_pattern": None,
        "stop_words": ParamSpec(
            name="stop_words",
            annotation='CategoricalValue("english", None)',
            default="None",
        ),
    },
    "TfidfVectorizer": {
        # Avoid runtime-invalid options for raw text pipeline execution.
        "input": None,
        "tokenizer": None,
        "token_pattern": None,
        "stop_words": ParamSpec(
            name="stop_words",
            annotation='CategoricalValue("english", None)',
            default="None",
        ),
        "ngram_range": ParamSpec(
            name="ngram_range",
            annotation='CategoricalValue("unigram", "bigram", "trigram")',
            default='"unigram"',
            convert_with="ngram_range_from_label",
        ),
        "min_df": ParamSpec(
            name="min_df",
            annotation="ContinuousValue(0.0, 0.05)",
            default="0.0",
            convert_with="float",
        ),
        "max_features": ParamSpec(
            name="max_features",
            annotation="DiscreteValue(5000, 100000)",
            default="None",
            convert_with=None,
        ),
        # Suppress lower-priority params to make room for use_idf and sublinear_tf.
        "binary": None,
        "norm": None,
        "smooth_idf": None,
        "use_idf": ParamSpec(
            name="use_idf",
            annotation="BooleanValue()",
            default="True",
            convert_with="bool",
        ),
        "sublinear_tf": ParamSpec(
            name="sublinear_tf",
            annotation="BooleanValue()",
            default="False",
            convert_with="bool",
        ),
    },
}


def _fits_module_prefixes(module: str, prefixes: Iterable[str]) -> bool:
    return any(module.startswith(prefix) for prefix in prefixes)


def _is_text_vectorizer_module(module_name: str) -> bool:
    return module_name.startswith("sklearn.feature_extraction.text")


_REDUCED_DIMENSIONALITY_MODULE_PREFIXES: tuple[str, ...] = (
    "sklearn.decomposition",
    "sklearn.manifold",
    "sklearn.random_projection",
    "sklearn.cross_decomposition",
)

_SELECTED_FEATURE_MODULE_PREFIXES: tuple[str, ...] = ("sklearn.feature_selection",)

_EXPANDED_FEATURE_MODULE_PREFIXES: tuple[str, ...] = ("sklearn.kernel_approximation",)

_EXPANDED_FEATURE_CLASS_NAMES: frozenset[str] = frozenset(
    {"PolynomialFeatures", "SplineTransformer"}
)

_RUNTIME_PROBE_MODULE_PREFIXES: tuple[str, ...] = (
    "sklearn.discriminant_analysis",
    "sklearn.feature_extraction.text",
    "sklearn.feature_selection",
    "sklearn.neighbors",
    "sklearn.neural_network",
    "sklearn.preprocessing",
)


def _infer_transformer_output_type(module_name: str, class_name: str) -> str:
    if _fits_module_prefixes(module_name, _REDUCED_DIMENSIONALITY_MODULE_PREFIXES):
        return "ReducedDimensionalityMatrix"
    if _fits_module_prefixes(module_name, _SELECTED_FEATURE_MODULE_PREFIXES):
        return "SelectedFeatureMatrix"
    if _fits_module_prefixes(module_name, _EXPANDED_FEATURE_MODULE_PREFIXES):
        return "ExpandedFeatureMatrix"
    if class_name in _EXPANDED_FEATURE_CLASS_NAMES:
        return "ExpandedFeatureMatrix"
    return "MatrixContinuousDense"


def _parameter_name_is_non_negative(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith(("n_", "max_", "min_", "num_")) or any(
        token in lowered
        for token in (
            "clusters",
            "components",
            "depth",
            "degree",
            "estimators",
            "features",
            "iter",
            "neighbors",
        )
    )


def _parameter_name_is_positive(name: str) -> bool:
    lowered = name.lower()
    if lowered == "c":
        return True
    return any(
        token in lowered
        for token in (
            "alpha",
            "beta",
            "eps",
            "epsilon",
            "gamma",
            "lambda",
            "learning_rate",
            "l1_ratio",
            "tol",
        )
    )


def _normalize_float(value: float) -> float:
    return float(f"{value:.6g}")


def _is_valid_categorical_string_option(value: str) -> bool:
    lowered = value.lower()
    if lowered in _DOC_OPTION_SKIP_VALUES:
        return False
    if len(value) > 40:
        return False
    if any(char.isspace() for char in value):
        return False
    return _VALID_CATEGORICAL_TOKEN_PATTERN.fullmatch(value) is not None


def _literal_source(value: object) -> str | None:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        float_value = float(value)
        if not math.isfinite(float_value):
            return None
        return repr(_normalize_float(float_value))
    if isinstance(value, str):
        return repr(value)
    return None


def _parse_categorical_annotation(annotation: str) -> tuple[object, ...] | None:
    try:
        expr = ast.parse(annotation, mode="eval").body
    except Exception:
        return None
    if not isinstance(expr, ast.Call):
        return None
    if not isinstance(expr.func, ast.Name) or expr.func.id != "CategoricalValue":
        return None

    options: list[object] = []
    for argument in expr.args:
        try:
            option = ast.literal_eval(argument)
        except Exception:
            return None
        options.append(option)
    return tuple(options)


def _parse_default_literal(default: str) -> object | None:
    try:
        return ast.literal_eval(default)
    except Exception:
        return None


def _validate_spec_class_name(class_name: str) -> None:
    if class_name.startswith(("Sklearn", "Nltk")):
        raise ValueError(
            f"Generated wrapper class '{class_name}' uses a synthetic prefix."
        )
    if class_name.endswith("Stateful"):
        raise ValueError(
            f"Generated wrapper class '{class_name}' uses a synthetic suffix."
        )


def _validate_param_spec(*, wrapper_class_name: str, param: ParamSpec) -> None:
    if param.annotation.startswith("CategoricalValue("):
        options = _parse_categorical_annotation(param.annotation)
        if options is None:
            raise ValueError(
                f"{wrapper_class_name}.{param.name}: invalid categorical annotation "
                f"{param.annotation!r}"
            )
        if len(options) < 2:
            raise ValueError(
                f"{wrapper_class_name}.{param.name}: categorical option set "
                "must include at least two options."
            )

        for option in options:
            if isinstance(option, str) and not _is_valid_categorical_string_option(
                option
            ):
                raise ValueError(
                    f"{wrapper_class_name}.{param.name}: invalid categorical option "
                    f"{option!r}."
                )

        default_literal = _parse_default_literal(param.default)
        if default_literal is None and param.default != "None":
            raise ValueError(
                f"{wrapper_class_name}.{param.name}: default literal {param.default!r} "
                "cannot be parsed."
            )
        if default_literal not in options:
            raise ValueError(
                f"{wrapper_class_name}.{param.name}: default {default_literal!r} "
                f"is not in categorical options {options!r}."
            )


def validate_wrapper_specs(specs: Sequence[WrapperSpec]) -> None:
    for spec in specs:
        _validate_spec_class_name(spec.class_name)
        for param in spec.params:
            _validate_param_spec(wrapper_class_name=spec.class_name, param=param)


def _try_construct_with_value(
    cls: type[object],
    *,
    parameter_name: str,
    value: object,
    validate_runtime: bool = False,
) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator = cls(**{parameter_name: value})
            validate_params = getattr(estimator, "_validate_params", None)
            if callable(validate_params):
                validate_params()
            if (
                validate_runtime
                and _should_runtime_probe_class(cls)
                and not _probe_estimator_runtime(cls, estimator)
            ):
                return False
        return True
    except Exception:
        return False


def _should_runtime_probe_class(cls: type[object]) -> bool:
    return _fits_module_prefixes(cls.__module__, _RUNTIME_PROBE_MODULE_PREFIXES)


def _probe_estimator_runtime(cls: type[object], estimator: object) -> bool:
    """Run a tiny fit/predict/transform probe for estimator compatibility.

    Discovery is intentionally conservative: a parameter candidate is accepted only when
    it passes sklearn validation and this smoke probe.
    """

    try:
        import numpy as np
        from sklearn.base import (
            ClassifierMixin,
            ClusterMixin,
            RegressorMixin,
            TransformerMixin,
        )
    except Exception:
        # If probe dependencies are unavailable, keep constructor/validation outcome.
        return True

    docs = [
        "short text sample",
        "hypergoal wrapper discovery probe",
        "vectorizer fit transform probe",
    ]
    X_classification = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.5, 0.5, 0.2],
            [0.2, 0.7, 0.8],
            [1.2, 0.1, 0.3],
            [0.9, 0.9, 0.4],
        ],
        dtype=float,
    )
    y_classification = np.asarray([0, 1, 0, 1, 1, 0], dtype=int)
    X_regression = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.5, 0.5, 0.2],
            [0.2, 0.7, 0.8],
            [1.2, 0.1, 0.3],
            [0.9, 0.9, 0.4],
            [0.4, 0.2, 0.9],
            [0.7, 0.8, 0.1],
        ],
        dtype=float,
    )
    y_regression = np.asarray([0.1, 0.9, 0.4, 0.8, 1.1, 0.7, 0.3, 0.6], dtype=float)

    try:
        is_classifier = issubclass(cls, ClassifierMixin)
        is_regressor = issubclass(cls, RegressorMixin)
        is_cluster = issubclass(cls, ClusterMixin)
        is_transformer = issubclass(cls, TransformerMixin)
    except TypeError:
        return True

    if _is_text_vectorizer_module(cls.__module__):
        if not hasattr(estimator, "transform"):
            return False
        return _probe_text_vectorizer(cast(_TextVectorizerEstimator, estimator), docs)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if is_classifier:
                classifier = cast(_ClassifierEstimator, estimator)
                classifier.fit(X_classification, y_classification)
                predictions = classifier.predict(X_classification)
                return len(cast(Sequence[object], predictions)) == len(y_classification)
            if is_regressor:
                regressor = cast(_RegressorEstimator, estimator)
                regressor.fit(X_regression, y_regression)
                predictions = regressor.predict(X_regression)
                return len(cast(Sequence[object], predictions)) == len(y_regression)
            if is_cluster:
                if hasattr(estimator, "fit_predict"):
                    clusterer_fit_predict = cast(_ClusterFitPredictEstimator, estimator)
                    predictions = clusterer_fit_predict.fit_predict(X_regression)
                    return len(cast(Sequence[object], predictions)) == len(X_regression)
                if hasattr(estimator, "predict"):
                    clusterer_predict = cast(_ClusterPredictEstimator, estimator)
                    clusterer_predict.fit(X_regression)
                    predictions = clusterer_predict.predict(X_regression)
                    return len(cast(Sequence[object], predictions)) == len(X_regression)
                return False
            if is_transformer:
                transformer = cast(_TransformerEstimator, estimator)
                transformed = transformer.fit_transform(X_regression)
                return (
                    transformed is not None
                    and hasattr(transformed, "__len__")
                    and len(cast(Sequence[object], transformed)) == len(X_regression)
                )
    except Exception:
        return False

    return True


def _parameter_doc_block(cls: type[object], parameter_name: str) -> tuple[str, ...]:
    doc = inspect.getdoc(cls)
    if not doc:
        return ()

    lines = doc.splitlines()
    marker = f"{parameter_name} :"
    for idx, line in enumerate(lines):
        if not line.strip().startswith(marker):
            continue
        block: list[str] = [line]
        for follow in lines[idx + 1 :]:
            stripped = follow.strip()
            if not stripped:
                block.append(follow)
                continue
            if _DOC_PARAMETER_HEADER_PATTERN.match(stripped):
                break
            block.append(follow)
        return tuple(block)
    return ()


def _parse_doc_option_token(raw: str) -> object | None:
    token = raw.strip().strip(",")
    if not token:
        return None

    lowered = token.lower()
    if lowered in _DOC_OPTION_SKIP_VALUES:
        return None

    if token in {"None", "True", "False"}:
        return ast.literal_eval(token)

    if token.startswith(("'", '"')):
        try:
            parsed = ast.literal_eval(token)
        except Exception:
            return None
        if isinstance(parsed, str) and not _is_valid_categorical_string_option(parsed):
            return None
        return parsed

    try:
        parsed = ast.literal_eval(token)
    except Exception:
        return None
    if isinstance(parsed, (bool, int, float, str)) or parsed is None:
        if isinstance(parsed, float) and not math.isfinite(parsed):
            return None
        if isinstance(parsed, str) and not _is_valid_categorical_string_option(parsed):
            return None
        return parsed
    return None


def _discover_categorical_options_from_docs(
    cls: type[object],
    *,
    parameter_name: str,
    default_value: object,
) -> tuple[object, ...]:
    block = _parameter_doc_block(cls, parameter_name)
    if not block:
        return ()

    text = " ".join(block)
    options: list[object] = []
    seen: set[str] = set()

    def _add_option(candidate: object) -> None:
        if isinstance(candidate, str) and not _is_valid_categorical_string_option(
            candidate
        ):
            return
        literal = _literal_source(candidate)
        if literal is None or literal in seen:
            return
        if not _try_construct_with_value(
            cls,
            parameter_name=parameter_name,
            value=candidate,
            validate_runtime=True,
        ):
            return
        options.append(candidate)
        seen.add(literal)

    for match in _DOC_BRACED_OPTIONS_PATTERN.finditer(text):
        for token in match.group(1).split(","):
            parsed = _parse_doc_option_token(token)
            if parsed is not None:
                _add_option(parsed)

    if len(options) < 2:
        for _, token in _DOC_QUOTED_OPTIONS_PATTERN.findall(text):
            parsed = _parse_doc_option_token(repr(token))
            if parsed is not None:
                _add_option(parsed)

    if _literal_source(default_value) is not None:
        _add_option(default_value)

    if len(options) < 2:
        return ()

    return tuple(options[:_MAX_CATEGORICAL_OPTIONS_PER_PARAM])


def _numeric_doc_bounds(
    cls: type[object],
    *,
    parameter_name: str,
) -> tuple[float, float] | None:
    block = _parameter_doc_block(cls, parameter_name)
    if not block:
        return None

    text = " ".join(block)
    match = _DOC_NUMERIC_RANGE_PATTERN.search(text)
    if match is not None:
        low = float(match.group(1))
        high = float(match.group(2))
        return (min(low, high), max(low, high))

    min_match = _DOC_MIN_BOUND_PATTERN.search(text)
    max_match = _DOC_MAX_BOUND_PATTERN.search(text)
    if min_match is None and max_match is None:
        return None

    low = float(min_match.group(1)) if min_match is not None else float("-inf")
    high = float(max_match.group(1)) if max_match is not None else float("inf")
    if low > high:
        return None
    return (low, high)


def _validated_int_bounds(
    cls: type[object],
    *,
    parameter_name: str,
    default_value: int,
) -> tuple[int, int] | None:
    if abs(default_value) > 100_000:
        return None

    non_negative = _parameter_name_is_non_negative(parameter_name)
    if default_value > 0:
        span = max(1, default_value // 2)
        if default_value <= 2:
            low = default_value
        else:
            low = default_value - span
        high = default_value + max(2, default_value)
    elif default_value == 0:
        if non_negative:
            low = 0
            high = 16
        else:
            low = -8
            high = 8
    else:
        span = max(1, abs(default_value))
        low = default_value - span
        high = default_value + max(2, span // 2)

    if non_negative:
        low = max(0, low)
    if low == high:
        high = low + 1

    doc_bounds = _numeric_doc_bounds(cls, parameter_name=parameter_name)
    if doc_bounds is not None:
        if math.isfinite(doc_bounds[0]):
            low = max(low, math.ceil(doc_bounds[0]))
        if math.isfinite(doc_bounds[1]):
            high = min(high, math.floor(doc_bounds[1]))
        if low >= high:
            return None

    low_valid = _try_construct_with_value(cls, parameter_name=parameter_name, value=low)
    high_valid = _try_construct_with_value(
        cls, parameter_name=parameter_name, value=high
    )
    if not low_valid:
        low = default_value
    if not high_valid:
        high = default_value
    if low == high:
        return None
    return (min(low, high), max(low, high))


def _validated_float_bounds(
    cls: type[object],
    *,
    parameter_name: str,
    default_value: float,
) -> tuple[float, float] | None:
    if not math.isfinite(default_value):
        return None

    positive = _parameter_name_is_positive(parameter_name)
    non_negative = _parameter_name_is_non_negative(parameter_name)
    if default_value > 0.0:
        low = default_value / 10.0
        high = default_value * 10.0
    elif default_value == 0.0:
        if positive:
            low = 1e-6
            high = 1.0
        elif non_negative:
            low = 0.0
            high = 1.0
        else:
            low = -1.0
            high = 1.0
    else:
        low = default_value * 10.0
        high = default_value / 10.0

    low = max(-1_000_000.0, low)
    high = min(1_000_000.0, high)

    doc_bounds = _numeric_doc_bounds(cls, parameter_name=parameter_name)
    if doc_bounds is not None:
        if math.isfinite(doc_bounds[0]):
            low = max(low, doc_bounds[0])
        if math.isfinite(doc_bounds[1]):
            high = min(high, doc_bounds[1])
        if low >= high:
            return None

    low = _normalize_float(low)
    high = _normalize_float(high)

    low_valid = _try_construct_with_value(cls, parameter_name=parameter_name, value=low)
    high_valid = _try_construct_with_value(
        cls, parameter_name=parameter_name, value=high
    )
    if not low_valid:
        low = default_value
    if not high_valid:
        high = default_value
    if low == high:
        return None
    return (min(low, high), max(low, high))


def _discover_param_specs_for_estimator(cls: type[object]) -> tuple[ParamSpec, ...]:
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return ()

    discovered: list[ParamSpec] = []
    class_overrides = _DISCOVERY_PARAM_OVERRIDES.get(cls.__name__, {})

    for parameter in signature.parameters.values():
        if len(discovered) >= _MAX_DISCOVERED_PARAMS_PER_WRAPPER:
            break
        if parameter.name == "self":
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            continue
        if parameter.default is inspect.Parameter.empty:
            continue
        if parameter.name in DEFAULT_DISCOVERY_EXCLUDED_PARAMETER_NAMES:
            continue

        if parameter.name in class_overrides:
            override = class_overrides[parameter.name]
            if override is not None:
                discovered.append(override)
            continue

        default_value = parameter.default
        if isinstance(default_value, bool):
            discovered.append(
                ParamSpec(
                    name=parameter.name,
                    annotation="BooleanValue()",
                    default="True" if default_value else "False",
                    convert_with="bool",
                )
            )
            continue

        if isinstance(default_value, numbers.Integral):
            int_default = int(default_value)
            bounds = _validated_int_bounds(
                cls,
                parameter_name=parameter.name,
                default_value=int_default,
            )
            if bounds is None:
                continue
            discovered.append(
                ParamSpec(
                    name=parameter.name,
                    annotation=f"DiscreteValue({bounds[0]}, {bounds[1]})",
                    default=str(int_default),
                    convert_with="int",
                )
            )
            continue

        if isinstance(default_value, numbers.Real):
            float_default = float(default_value)
            bounds = _validated_float_bounds(
                cls,
                parameter_name=parameter.name,
                default_value=float_default,
            )
            if bounds is None:
                continue
            discovered.append(
                ParamSpec(
                    name=parameter.name,
                    annotation=(
                        f"ContinuousValue({repr(bounds[0])}, {repr(bounds[1])})"
                    ),
                    default=repr(float_default),
                    convert_with="float",
                )
            )
            continue

        if isinstance(default_value, str) or default_value is None:
            options = _discover_categorical_options_from_docs(
                cls,
                parameter_name=parameter.name,
                default_value=default_value,
            )
            if len(options) < 2:
                continue
            option_literals = [_literal_source(option) for option in options]
            if any(literal is None for literal in option_literals):
                continue
            default_literal = _literal_source(default_value)
            if default_literal is None:
                continue
            discovered.append(
                ParamSpec(
                    name=parameter.name,
                    annotation="CategoricalValue("
                    + ", ".join(cast(Sequence[str], option_literals))
                    + ")",
                    default=default_literal,
                )
            )

    return tuple(discovered)


def _probe_text_vectorizer(
    estimator: _TextVectorizerEstimator,
    docs: Sequence[str],
) -> bool:
    def _rows(value: object) -> int | None:
        if hasattr(value, "shape"):
            shape = cast(object, value).shape
            if isinstance(shape, tuple) and len(shape) > 0:
                maybe_rows = shape[0]
                if isinstance(maybe_rows, int):
                    return maybe_rows
        try:
            return len(cast(Sequence[object], value))
        except Exception:
            return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if hasattr(estimator, "fit_transform"):
                trained = cast(Sequence[object], estimator.fit_transform(docs))
            elif hasattr(estimator, "fit") and hasattr(estimator, "transform"):
                cast(object, estimator).fit(docs)
                trained = cast(Sequence[object], estimator.transform(docs))
            else:
                trained = cast(Sequence[object], estimator.transform(docs))
            transformed = cast(Sequence[object], estimator.transform(docs))
    except Exception:
        return False

    trained_rows = _rows(trained)
    transformed_rows = _rows(transformed)
    return trained_rows == len(docs) and transformed_rows == len(docs)


def discover_wrapper_specs(
    *,
    max_wrappers: int | None = None,
    module_prefixes: tuple[str, ...] = DEFAULT_DISCOVERY_MODULE_PREFIXES,
    excluded_estimator_names: frozenset[
        str
    ] = DEFAULT_DISCOVERY_EXCLUDED_ESTIMATOR_NAMES,
) -> tuple[WrapperSpec, ...]:
    """Discover viable sklearn wrappers by probing default-constructible estimators.

    This intentionally favors robust wrappers over broad coverage.
    """

    if max_wrappers is not None and max_wrappers <= 0:
        raise ValueError("max_wrappers must be >= 1 when provided.")

    try:
        import numpy as np
        from sklearn.base import (
            ClassifierMixin,
            ClusterMixin,
            RegressorMixin,
            TransformerMixin,
        )
        from sklearn.utils import all_estimators
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Discovery mode requires numpy + scikit-learn. "
            "Install sklearn contrib dependencies first."
        ) from e

    X_classification = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.5, 0.5, 0.2],
            [0.2, 0.7, 0.8],
            [1.2, 0.1, 0.3],
            [0.9, 0.9, 0.4],
        ]
    )
    y_classification = np.asarray([0, 1, 0, 1, 1, 0], dtype=int)
    docs = [
        "This is a short test document",
        "HyperGOAL supports automatic machine learning pipelines",
        "Vectorizers transform text into feature matrices",
        "The quick brown fox jumps over the lazy dog",
        "Stateful wrappers must fit on train and transform on eval",
    ]
    X_regression = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.5, 0.5, 0.2],
            [0.2, 0.7, 0.8],
            [1.2, 0.1, 0.3],
            [0.9, 0.9, 0.4],
            [0.4, 0.2, 0.9],
            [0.7, 0.8, 0.1],
        ]
    )
    y_regression = np.asarray([0.1, 0.9, 0.4, 0.8, 1.1, 0.7, 0.3, 0.6], dtype=float)

    discovered: list[WrapperSpec] = []

    for name, cls in sorted(all_estimators(), key=lambda item: item[0]):
        if max_wrappers is not None and len(discovered) >= max_wrappers:
            break
        if name.startswith("_"):
            continue
        if name in excluded_estimator_names:
            continue
        if not _fits_module_prefixes(cls.__module__, module_prefixes):
            continue

        try:
            is_classifier = issubclass(cls, ClassifierMixin)
            is_regressor = issubclass(cls, RegressorMixin)
            is_cluster = issubclass(cls, ClusterMixin)
            is_transformer = issubclass(cls, TransformerMixin)
        except TypeError:
            continue

        is_text_vectorizer = _is_text_vectorizer_module(cls.__module__)
        if not (
            is_classifier
            or is_regressor
            or is_cluster
            or is_transformer
            or is_text_vectorizer
        ):
            continue

        try:
            est = cls()
        except Exception:
            continue

        if is_text_vectorizer:
            vectorizer = cast(_TextVectorizerEstimator, est)
            if not _probe_text_vectorizer(vectorizer, docs):
                continue
            run_kind: RunKind = "text_vectorizer_stateful"
            tags = ("sklearn", "vectorizer", "text", "stateful", "pipeline-aware")
            desc = (
                f"sklearn {name} vectorizer (stateful fit in train, transform in eval)"
            )
            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="text_vectorizer_stateful",
            )
            output_type = "MatrixContinuousDense"
        elif is_classifier:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    classifier = cast(_ClassifierEstimator, est)
                    classifier.fit(X_classification, y_classification)
                    pred = classifier.predict(X_classification)
                if len(cast(Sequence[object], pred)) != len(y_classification):
                    continue
            except Exception:
                continue
            run_kind = "classifier_stateful"
            tags = ("sklearn", "classifier", "stateful", "pipeline-aware")
            desc = f"sklearn {name} classifier (stateful fit in train, predict in eval)"
            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="classifier_stateful",
            )
            output_type = None
        elif is_regressor:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    regressor = cast(_RegressorEstimator, est)
                    regressor.fit(X_regression, y_regression)
                    pred = regressor.predict(X_regression)
                if len(cast(Sequence[object], pred)) != len(y_regression):
                    continue
            except Exception:
                continue
            run_kind = "regressor_stateful"
            tags = ("sklearn", "regressor", "stateful", "pipeline-aware")
            desc = f"sklearn {name} regressor (stateful fit in train, predict in eval)"
            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="regressor_stateful",
            )
            output_type = None
        elif is_cluster:
            predictions: Sequence[object] | None = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if hasattr(est, "fit_predict"):
                        clusterer = cast(_ClusterFitPredictEstimator, est)
                        predictions = cast(
                            Sequence[object], clusterer.fit_predict(X_regression)
                        )
                    elif hasattr(est, "predict"):
                        clusterer = cast(_ClusterPredictEstimator, est)
                        clusterer.fit(X_regression)
                        predictions = cast(
                            Sequence[object], clusterer.predict(X_regression)
                        )
                if predictions is None or len(predictions) != len(X_regression):
                    continue
            except Exception:
                continue
            run_kind = "cluster"
            tags = ("sklearn", "cluster")
            desc = f"sklearn {name} clusterer (fit_predict)"
            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="cluster",
            )
            output_type = None
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    transformer = cast(_TransformerEstimator, est)
                    out = transformer.fit_transform(X_regression)
                if out is None or not hasattr(out, "__len__"):
                    continue
                if len(cast(Sequence[object], out)) != len(X_regression):
                    continue
                if not hasattr(transformer, "transform"):
                    continue
                eval_out = transformer.transform(X_regression[:2])
                if eval_out is None or not hasattr(eval_out, "__len__"):
                    continue
                if len(cast(Sequence[object], eval_out)) != 2:
                    continue
            except Exception:
                continue
            run_kind = "transformer_stateful"
            tags = ("sklearn", "transformer", "stateful", "pipeline-aware")
            desc = (
                f"sklearn {name} transformer (stateful fit in train, transform in eval)"
            )
            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="transformer_stateful",
            )
            output_type = _infer_transformer_output_type(cls.__module__, name)

        discovered.append(
            WrapperSpec(
                class_name=class_name,
                sklearn_module=cls.__module__,
                sklearn_class=name,
                run_kind=run_kind,
                description=desc,
                tags=tags,
                output_type=output_type,
                params=_discover_param_specs_for_estimator(cls),
            )
        )

    discovered_class_names = {spec.class_name for spec in discovered}

    try:
        from sklearn.feature_extraction import text as sklearn_text
    except Exception:
        sklearn_text = None

    if sklearn_text is not None:
        for name, cls in sorted(inspect.getmembers(sklearn_text, inspect.isclass)):
            if max_wrappers is not None and len(discovered) >= max_wrappers:
                break
            if name.startswith("_"):
                continue
            if name in excluded_estimator_names:
                continue
            if not _is_text_vectorizer_module(cls.__module__):
                continue

            class_name = canonical_wrapper_class_name(
                sklearn_class=name,
                run_kind="text_vectorizer_stateful",
            )
            if class_name in discovered_class_names:
                continue

            try:
                estimator = cast(_TextVectorizerEstimator, cls())
            except Exception:
                continue
            if not _probe_text_vectorizer(estimator, docs):
                continue

            discovered.append(
                WrapperSpec(
                    class_name=class_name,
                    sklearn_module=cls.__module__,
                    sklearn_class=name,
                    run_kind="text_vectorizer_stateful",
                    description=(
                        f"sklearn {name} vectorizer "
                        "(stateful fit in train, transform in eval)"
                    ),
                    tags=(
                        "sklearn",
                        "vectorizer",
                        "text",
                        "stateful",
                        "pipeline-aware",
                    ),
                    output_type="MatrixContinuousDense",
                    params=_discover_param_specs_for_estimator(cls),
                )
            )
            discovered_class_names.add(class_name)

    return tuple(sorted(discovered, key=lambda spec: spec.class_name))


def sorted_specs(
    *,
    discover: bool = False,
    max_wrappers: int | None = None,
) -> tuple[WrapperSpec, ...]:
    """Return deterministic wrapper specs.

    If discovery is enabled, discovered wrappers are merged with curated overrides.
    """

    def _canonicalize(spec: WrapperSpec) -> WrapperSpec:
        canonical_name = canonical_wrapper_class_name(
            sklearn_class=spec.sklearn_class,
            run_kind=spec.run_kind,
        )
        return replace(spec, class_name=canonical_name)

    curated = tuple(_canonicalize(spec) for spec in CURATED_WRAPPERS)

    if not discover:
        ordered = tuple(sorted(curated, key=lambda spec: spec.class_name))
        validate_wrapper_specs(ordered)
        return ordered

    merged: dict[str, WrapperSpec] = {
        canonical_wrapper_class_name(
            sklearn_class=spec.sklearn_class, run_kind=spec.run_kind
        ): _canonicalize(spec)
        for spec in discover_wrapper_specs(max_wrappers=max_wrappers)
    }
    # Curated wrappers override discovered entries to keep hand-tuned params/metadata.
    merged.update({spec.class_name: spec for spec in curated})
    ordered = tuple(sorted(merged.values(), key=lambda spec: spec.class_name))
    validate_wrapper_specs(ordered)
    return ordered
