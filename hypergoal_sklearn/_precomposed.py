"""Precomposed classical pipeline wrappers for the dilution search surface.

Each wrapper in this module hard-binds one sklearn text vectorizer to one sklearn
classifier and exposes the union of both components' tunable hyperparameters as flat
keyword-only parameters on its ``__init__``. This makes each composite a
*single-decision* peer of the encoder-classifier finetune wrappers at the grammar
root, in contrast to the compositional classical pipeline reached through two
decisions (vectorizer then classifier) in the default sklearn surface.

The module is **not** auto-imported from ``hypergoal_sklearn.__init__``. The 36
generated classes register only when the dilution experiment common module — or any
other explicit caller — invokes :func:`register_precomposed_classical_wrappers`.
That double-isolation (tag isolation at the search-space layer plus import isolation
at the registry layer) guarantees the Combined and Classical surfaces remain unchanged.

Every generated wrapper carries exactly one tag, ``"precomposed-classical"``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path

import sklearn  # noqa: F401  (load sklearn before importing concrete classes)
from sklearn.ensemble import (
    AdaBoostClassifier as _SklearnAdaBoostClassifier,
    ExtraTreesClassifier as _SklearnExtraTreesClassifier,
    RandomForestClassifier as _SklearnRandomForestClassifier,
)
from sklearn.feature_extraction.text import (
    CountVectorizer as _SklearnCountVectorizer,
    HashingVectorizer as _SklearnHashingVectorizer,
    TfidfVectorizer as _SklearnTfidfVectorizer,
)
from sklearn.linear_model import (
    LogisticRegression as _SklearnLogisticRegression,
    PassiveAggressiveClassifier as _SklearnPassiveAggressiveClassifier,
    RidgeClassifier as _SklearnRidgeClassifier,
    SGDClassifier as _SklearnSGDClassifier,
)
from sklearn.naive_bayes import (
    BernoulliNB as _SklearnBernoulliNB,
    ComplementNB as _SklearnComplementNB,
    MultinomialNB as _SklearnMultinomialNB,
)
from sklearn.neighbors import KNeighborsClassifier as _SklearnKNeighborsClassifier
from sklearn.svm import LinearSVC as _SklearnLinearSVC
from sklearn.tree import DecisionTreeClassifier as _SklearnDecisionTreeClassifier

import hypergoal_sklearn as _hypergoal_sklearn
from hypergoal.core.registry import register_algorithm
from hypergoal.optimization.search.result import JsonValue
from hypergoal.types import Document, Seq, Target, VectorCategorical
from hypergoal_sklearn._generated import (
    AdaBoostClassifier as _AdaBoostClassifierWrapper,
    BernoulliNB as _BernoulliNBWrapper,
    ComplementNB as _ComplementNBWrapper,
    CountVectorizer as _CountVectorizerWrapper,
    DecisionTreeClassifier as _DecisionTreeClassifierWrapper,
    ExtraTreesClassifier as _ExtraTreesClassifierWrapper,
    HashingVectorizer as _HashingVectorizerWrapper,
    KNeighborsClassifier as _KNeighborsClassifierWrapper,
    LinearSVC as _LinearSVCWrapper,
    LogisticRegression as _LogisticRegressionWrapper,
    MultinomialNB as _MultinomialNBWrapper,
    PassiveAggressiveClassifier as _PassiveAggressiveClassifierWrapper,
    RandomForestClassifier as _RandomForestClassifierWrapper,
    RidgeClassifier as _RidgeClassifierWrapper,
    SGDClassifier as _SGDClassifierWrapper,
    TfidfVectorizer as _TfidfVectorizerWrapper,
)
from hypergoal_sklearn._manual import (
    ngram_range_from_label,
    normalize_ngram_range_replay_params,
)
from hypergoal_sklearn._stateful import SklearnStatefulWrapper

_PRECOMPOSED_CLASSICAL_TAG = "precomposed-classical"
_CLASSIFIER_RENAME_PREFIX = "classifier_"


def _resolve_init_annotations(wrapper_cls: type) -> dict[str, object]:
    """Resolve the typed-value annotations on a source wrapper's ``__init__``.

    The wrappers in ``hypergoal_sklearn/_generated.py`` use
    ``from __future__ import annotations``, so ``inspect.signature(...).annotation``
    returns strings such as ``"DiscreteValue(5000, 100000)"``. The grammar resolves
    these by evaluating them in the source function's globals (see
    ``hypergoal/core/grammar/cfg.py:300``). We follow the same approach here so the
    merged signature on each precomposed wrapper carries the original typed-value
    instances, not stringified placeholders.
    """

    init_fn = wrapper_cls.__init__
    signature = inspect.signature(init_fn)
    globalns = getattr(init_fn, "__globals__", {})
    localns = dict(getattr(wrapper_cls, "__dict__", {}))
    resolved: dict[str, object] = {}
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        annotation = parameter.annotation
        if isinstance(annotation, str):
            try:
                annotation = eval(annotation, globalns, localns)  # noqa: S307
            except Exception as exc:  # pragma: no cover - guard against drift
                raise ValueError(
                    f"Failed to resolve annotation {annotation!r} on "
                    f"{wrapper_cls.__name__}.__init__ parameter {name!r}."
                ) from exc
        resolved[name] = annotation
    return resolved


def _coerce_parameter_value(
    *,
    name: str,
    value: object,
    source_wrapper_cls: type,
    resolved_annotation: object,
) -> object:
    """Apply the source wrapper's materialization for one parameter value.

    The signature-source wrappers in ``_generated.py`` cast their inputs (``int``,
    ``float``, ``bool``), translate ``ngram_range`` labels to tuples via
    ``ngram_range_from_label``, and otherwise pass values through. We replicate the
    minimal set of materializations we need here without instantiating the source
    wrappers themselves.
    """

    if name == "ngram_range" and source_wrapper_cls in (
        _TfidfVectorizerWrapper,
        _CountVectorizerWrapper,
    ):
        return ngram_range_from_label(str(value))
    annotation_name = type(resolved_annotation).__name__
    if annotation_name == "BooleanValue":
        return bool(value)
    if annotation_name == "ContinuousValue":
        if value is None:
            return value
        return float(value)
    if annotation_name == "DiscreteValue":
        if value is None:
            return value
        return int(value)
    return value


def _build_init_function(
    *,
    vectorizer_cls: type,
    classifier_cls: type,
    vectorizer_wrapper_cls: type,
    classifier_wrapper_cls: type,
    vec_param_names: tuple[str, ...],
    clf_param_names: tuple[str, ...],
    classifier_param_rename: Mapping[str, str],
    merged_signature: inspect.Signature,
    resolved_vec_annotations: Mapping[str, object],
    resolved_clf_annotations: Mapping[str, object],
):
    """Construct the dynamic ``__init__`` for one precomposed wrapper class."""

    def __init__(self: SklearnStatefulWrapper, **kwargs: object) -> None:
        bound = merged_signature.bind_partial(**kwargs)
        bound.apply_defaults()
        constructor_kwargs: dict[str, object] = {}
        vectorizer_kwargs: dict[str, object] = {}
        classifier_kwargs: dict[str, object] = {}

        for name in vec_param_names:
            raw = bound.arguments[name]
            materialized = _coerce_parameter_value(
                name=name,
                value=raw,
                source_wrapper_cls=vectorizer_wrapper_cls,
                resolved_annotation=resolved_vec_annotations[name],
            )
            constructor_kwargs[name] = raw
            vectorizer_kwargs[name] = materialized

        for name in clf_param_names:
            exposed = classifier_param_rename.get(name, name)
            raw = bound.arguments[exposed]
            materialized = _coerce_parameter_value(
                name=name,
                value=raw,
                source_wrapper_cls=classifier_wrapper_cls,
                resolved_annotation=resolved_clf_annotations[name],
            )
            # Preserve the *exposed* name in constructor_kwargs (used for replay).
            constructor_kwargs[exposed] = raw
            classifier_kwargs[name] = materialized

        self._vectorizer_cls = vectorizer_cls
        self._classifier_cls = classifier_cls
        self._vectorizer_kwargs = vectorizer_kwargs
        self._classifier_kwargs = classifier_kwargs
        self._vectorizer = vectorizer_cls(**vectorizer_kwargs)
        self._classifier = classifier_cls(**classifier_kwargs)
        self._constructor_kwargs = constructor_kwargs
        self._mode = "train"

    return __init__


def _build_run_method():
    """Construct the dispatch ``run(...)`` method for one precomposed wrapper."""

    def run(
        self: SklearnStatefulWrapper,
        X: Seq[Document],
        y: Target[VectorCategorical],
    ) -> VectorCategorical:
        docs = [str(value) for value in X]
        if self._mode == "train":
            matrix = self._vectorizer.fit_transform(docs)
            self._classifier.fit(matrix, y)
            return self._classifier.predict(matrix)
        matrix = self._vectorizer.transform(docs)
        return self._classifier.predict(matrix)

    return run


def _build_reset_method():
    """Construct the ``reset()`` override that re-instantiates both sub-estimators."""

    def reset(self: SklearnStatefulWrapper) -> None:
        self._mode = "train"
        self._vectorizer = self._vectorizer_cls(**self._vectorizer_kwargs)
        self._classifier = self._classifier_cls(**self._classifier_kwargs)

    return reset


def _build_normalize_replay_params_classmethod():
    """Return the ``normalize_replay_params`` classmethod for ngram-bearing wrappers."""

    def normalize_replay_params(
        cls: type,
        params: Mapping[str, JsonValue],
        *,
        field: str,
    ) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
        return normalize_ngram_range_replay_params(
            params=params,
            field=field,
            algorithm_fqcn=f"{cls.__module__}.{cls.__qualname__}",
        )

    return classmethod(normalize_replay_params)


def _make_precomposed_classical_wrapper(
    *,
    vectorizer_cls: type,
    classifier_cls: type,
    vectorizer_wrapper_cls: type,
    classifier_wrapper_cls: type,
    wrapper_name: str,
) -> type[SklearnStatefulWrapper]:
    """Build, register, and return one precomposed classical wrapper class.

    The merged keyword-only ``__init__`` is the union of the source vectorizer and
    classifier wrappers' signatures. When the same parameter name appears on both
    sides, the classifier-side parameter is exposed on the merged signature with a
    ``classifier_`` prefix; if the prefixed name is itself already in use, the
    factory raises ``ValueError`` (an unresolvable collision; never happens in the
    current catalog).
    """

    vec_init_params = inspect.signature(vectorizer_wrapper_cls.__init__).parameters
    clf_init_params = inspect.signature(classifier_wrapper_cls.__init__).parameters
    vec_param_names = tuple(name for name in vec_init_params if name != "self")
    clf_param_names = tuple(name for name in clf_init_params if name != "self")

    resolved_vec_annotations = _resolve_init_annotations(vectorizer_wrapper_cls)
    resolved_clf_annotations = _resolve_init_annotations(classifier_wrapper_cls)

    classifier_param_rename: dict[str, str] = {}
    for name in clf_param_names:
        if name in vec_param_names:
            prefixed = f"{_CLASSIFIER_RENAME_PREFIX}{name}"
            if prefixed in vec_param_names or prefixed in clf_param_names:
                raise ValueError(
                    f"Unresolvable parameter name collision: {name!r} appears in both "
                    f"{vectorizer_wrapper_cls.__name__}.__init__ and "
                    f"{classifier_wrapper_cls.__name__}.__init__, and the classifier "
                    f"already declares {prefixed!r}."
                )
            classifier_param_rename[name] = prefixed

    merged_parameters: list[inspect.Parameter] = []
    annotations: dict[str, object] = {}
    for name in vec_param_names:
        original = vec_init_params[name]
        annotation = resolved_vec_annotations[name]
        merged_parameters.append(
            inspect.Parameter(
                name=name,
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=original.default,
                annotation=annotation,
            )
        )
        annotations[name] = annotation
    for name in clf_param_names:
        original = clf_init_params[name]
        annotation = resolved_clf_annotations[name]
        exposed = classifier_param_rename.get(name, name)
        merged_parameters.append(
            inspect.Parameter(
                name=exposed,
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=original.default,
                annotation=annotation,
            )
        )
        annotations[exposed] = annotation

    seen: set[str] = set()
    for parameter in merged_parameters:
        if parameter.name in seen:
            raise ValueError(
                f"Unresolvable parameter name collision in {wrapper_name!r}: "
                f"{parameter.name!r} appears twice after applying the classifier rename rule."
            )
        seen.add(parameter.name)

    merged_signature = inspect.Signature(
        parameters=merged_parameters, return_annotation=None
    )

    init_fn = _build_init_function(
        vectorizer_cls=vectorizer_cls,
        classifier_cls=classifier_cls,
        vectorizer_wrapper_cls=vectorizer_wrapper_cls,
        classifier_wrapper_cls=classifier_wrapper_cls,
        vec_param_names=vec_param_names,
        clf_param_names=clf_param_names,
        classifier_param_rename=classifier_param_rename,
        merged_signature=merged_signature,
        resolved_vec_annotations=resolved_vec_annotations,
        resolved_clf_annotations=resolved_clf_annotations,
    )
    init_fn.__signature__ = merged_signature
    init_fn.__annotations__ = {**annotations, "return": type(None)}
    init_fn.__qualname__ = f"{wrapper_name}.__init__"
    init_fn.__name__ = "__init__"

    run_fn = _build_run_method()
    run_fn.__qualname__ = f"{wrapper_name}.run"
    reset_fn = _build_reset_method()
    reset_fn.__qualname__ = f"{wrapper_name}.reset"

    namespace: dict[str, object] = {
        "__init__": init_fn,
        "run": run_fn,
        "reset": reset_fn,
        "_precomposed_classifier_param_rename": dict(classifier_param_rename),
        "__module__": __name__,
        "__qualname__": wrapper_name,
    }
    if vectorizer_wrapper_cls in (_TfidfVectorizerWrapper, _CountVectorizerWrapper):
        namespace["normalize_replay_params"] = (
            _build_normalize_replay_params_classmethod()
        )

    new_cls = type(wrapper_name, (SklearnStatefulWrapper,), namespace)
    description = (
        f"Precomposed classical pipeline: sklearn {vectorizer_cls.__name__} + "
        f"{classifier_cls.__name__} (stateful fit_transform+fit in train, "
        f"transform+predict in eval)."
    )
    registered = register_algorithm(
        description=description, tags=[_PRECOMPOSED_CLASSICAL_TAG]
    )(new_cls)
    return registered


_PRECOMPOSED_CLASSICAL_CATALOG: tuple[tuple[type, type, type, type, str], ...] = (
    # Tfidf × 9 classifiers
    (
        _SklearnTfidfVectorizer,
        _SklearnLogisticRegression,
        _TfidfVectorizerWrapper,
        _LogisticRegressionWrapper,
        "TfidfLogisticRegression",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnLinearSVC,
        _TfidfVectorizerWrapper,
        _LinearSVCWrapper,
        "TfidfLinearSVC",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnSGDClassifier,
        _TfidfVectorizerWrapper,
        _SGDClassifierWrapper,
        "TfidfSGDClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnPassiveAggressiveClassifier,
        _TfidfVectorizerWrapper,
        _PassiveAggressiveClassifierWrapper,
        "TfidfPassiveAggressiveClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnRandomForestClassifier,
        _TfidfVectorizerWrapper,
        _RandomForestClassifierWrapper,
        "TfidfRandomForestClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnKNeighborsClassifier,
        _TfidfVectorizerWrapper,
        _KNeighborsClassifierWrapper,
        "TfidfKNeighborsClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnMultinomialNB,
        _TfidfVectorizerWrapper,
        _MultinomialNBWrapper,
        "TfidfMultinomialNB",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnComplementNB,
        _TfidfVectorizerWrapper,
        _ComplementNBWrapper,
        "TfidfComplementNB",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnBernoulliNB,
        _TfidfVectorizerWrapper,
        _BernoulliNBWrapper,
        "TfidfBernoulliNB",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnDecisionTreeClassifier,
        _TfidfVectorizerWrapper,
        _DecisionTreeClassifierWrapper,
        "TfidfDecisionTreeClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnExtraTreesClassifier,
        _TfidfVectorizerWrapper,
        _ExtraTreesClassifierWrapper,
        "TfidfExtraTreesClassifier",
    ),
    (
        _SklearnTfidfVectorizer,
        _SklearnRidgeClassifier,
        _TfidfVectorizerWrapper,
        _RidgeClassifierWrapper,
        "TfidfRidgeClassifier",
    ),
    # NearestCentroid is excluded: sparse input can crash the worker process.
    (
        _SklearnTfidfVectorizer,
        _SklearnAdaBoostClassifier,
        _TfidfVectorizerWrapper,
        _AdaBoostClassifierWrapper,
        "TfidfAdaBoostClassifier",
    ),
    # Count × 9 classifiers
    (
        _SklearnCountVectorizer,
        _SklearnLogisticRegression,
        _CountVectorizerWrapper,
        _LogisticRegressionWrapper,
        "CountLogisticRegression",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnLinearSVC,
        _CountVectorizerWrapper,
        _LinearSVCWrapper,
        "CountLinearSVC",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnSGDClassifier,
        _CountVectorizerWrapper,
        _SGDClassifierWrapper,
        "CountSGDClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnPassiveAggressiveClassifier,
        _CountVectorizerWrapper,
        _PassiveAggressiveClassifierWrapper,
        "CountPassiveAggressiveClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnRandomForestClassifier,
        _CountVectorizerWrapper,
        _RandomForestClassifierWrapper,
        "CountRandomForestClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnKNeighborsClassifier,
        _CountVectorizerWrapper,
        _KNeighborsClassifierWrapper,
        "CountKNeighborsClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnMultinomialNB,
        _CountVectorizerWrapper,
        _MultinomialNBWrapper,
        "CountMultinomialNB",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnComplementNB,
        _CountVectorizerWrapper,
        _ComplementNBWrapper,
        "CountComplementNB",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnBernoulliNB,
        _CountVectorizerWrapper,
        _BernoulliNBWrapper,
        "CountBernoulliNB",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnDecisionTreeClassifier,
        _CountVectorizerWrapper,
        _DecisionTreeClassifierWrapper,
        "CountDecisionTreeClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnExtraTreesClassifier,
        _CountVectorizerWrapper,
        _ExtraTreesClassifierWrapper,
        "CountExtraTreesClassifier",
    ),
    (
        _SklearnCountVectorizer,
        _SklearnRidgeClassifier,
        _CountVectorizerWrapper,
        _RidgeClassifierWrapper,
        "CountRidgeClassifier",
    ),
    # CountNearestCentroid omitted (see comment in Tfidf row above).
    (
        _SklearnCountVectorizer,
        _SklearnAdaBoostClassifier,
        _CountVectorizerWrapper,
        _AdaBoostClassifierWrapper,
        "CountAdaBoostClassifier",
    ),
    # Hashing × 11 classifiers (NB still excluded: HashingVectorizer emits signed features).
    (
        _SklearnHashingVectorizer,
        _SklearnLogisticRegression,
        _HashingVectorizerWrapper,
        _LogisticRegressionWrapper,
        "HashingLogisticRegression",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnLinearSVC,
        _HashingVectorizerWrapper,
        _LinearSVCWrapper,
        "HashingLinearSVC",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnSGDClassifier,
        _HashingVectorizerWrapper,
        _SGDClassifierWrapper,
        "HashingSGDClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnPassiveAggressiveClassifier,
        _HashingVectorizerWrapper,
        _PassiveAggressiveClassifierWrapper,
        "HashingPassiveAggressiveClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnRandomForestClassifier,
        _HashingVectorizerWrapper,
        _RandomForestClassifierWrapper,
        "HashingRandomForestClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnKNeighborsClassifier,
        _HashingVectorizerWrapper,
        _KNeighborsClassifierWrapper,
        "HashingKNeighborsClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnDecisionTreeClassifier,
        _HashingVectorizerWrapper,
        _DecisionTreeClassifierWrapper,
        "HashingDecisionTreeClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnExtraTreesClassifier,
        _HashingVectorizerWrapper,
        _ExtraTreesClassifierWrapper,
        "HashingExtraTreesClassifier",
    ),
    (
        _SklearnHashingVectorizer,
        _SklearnRidgeClassifier,
        _HashingVectorizerWrapper,
        _RidgeClassifierWrapper,
        "HashingRidgeClassifier",
    ),
    # HashingNearestCentroid omitted (see comment in Tfidf row above).
    (
        _SklearnHashingVectorizer,
        _SklearnAdaBoostClassifier,
        _HashingVectorizerWrapper,
        _AdaBoostClassifierWrapper,
        "HashingAdaBoostClassifier",
    ),
)


def _build_all_precomposed_wrappers() -> dict[str, type[SklearnStatefulWrapper]]:
    built: dict[str, type[SklearnStatefulWrapper]] = {}
    for (
        vectorizer_cls,
        classifier_cls,
        vectorizer_wrapper_cls,
        classifier_wrapper_cls,
        wrapper_name,
    ) in _PRECOMPOSED_CLASSICAL_CATALOG:
        built[wrapper_name] = _make_precomposed_classical_wrapper(
            vectorizer_cls=vectorizer_cls,
            classifier_cls=classifier_cls,
            vectorizer_wrapper_cls=vectorizer_wrapper_cls,
            classifier_wrapper_cls=classifier_wrapper_cls,
            wrapper_name=wrapper_name,
        )
    return built


_PRECOMPOSED_CLASSICAL_CLASSES: Mapping[str, type[SklearnStatefulWrapper]] = (
    _build_all_precomposed_wrappers()
)

# Expose each generated class as a module-level attribute so introspectors
# (``hypergoal examples info``, the inventory serializer, and tests that import a
# wrapper by name) can resolve them uniformly.
TfidfLogisticRegression = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfLogisticRegression"]
TfidfLinearSVC = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfLinearSVC"]
TfidfSGDClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfSGDClassifier"]
TfidfPassiveAggressiveClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "TfidfPassiveAggressiveClassifier"
]
TfidfRandomForestClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "TfidfRandomForestClassifier"
]
TfidfKNeighborsClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfKNeighborsClassifier"]
TfidfMultinomialNB = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfMultinomialNB"]
TfidfComplementNB = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfComplementNB"]
TfidfBernoulliNB = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfBernoulliNB"]
TfidfDecisionTreeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "TfidfDecisionTreeClassifier"
]
TfidfExtraTreesClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfExtraTreesClassifier"]
TfidfRidgeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfRidgeClassifier"]
TfidfAdaBoostClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["TfidfAdaBoostClassifier"]
CountLogisticRegression = _PRECOMPOSED_CLASSICAL_CLASSES["CountLogisticRegression"]
CountLinearSVC = _PRECOMPOSED_CLASSICAL_CLASSES["CountLinearSVC"]
CountSGDClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["CountSGDClassifier"]
CountPassiveAggressiveClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "CountPassiveAggressiveClassifier"
]
CountRandomForestClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "CountRandomForestClassifier"
]
CountKNeighborsClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["CountKNeighborsClassifier"]
CountMultinomialNB = _PRECOMPOSED_CLASSICAL_CLASSES["CountMultinomialNB"]
CountComplementNB = _PRECOMPOSED_CLASSICAL_CLASSES["CountComplementNB"]
CountBernoulliNB = _PRECOMPOSED_CLASSICAL_CLASSES["CountBernoulliNB"]
CountDecisionTreeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "CountDecisionTreeClassifier"
]
CountExtraTreesClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["CountExtraTreesClassifier"]
CountRidgeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["CountRidgeClassifier"]
CountAdaBoostClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["CountAdaBoostClassifier"]
HashingLogisticRegression = _PRECOMPOSED_CLASSICAL_CLASSES["HashingLogisticRegression"]
HashingLinearSVC = _PRECOMPOSED_CLASSICAL_CLASSES["HashingLinearSVC"]
HashingSGDClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["HashingSGDClassifier"]
HashingPassiveAggressiveClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "HashingPassiveAggressiveClassifier"
]
HashingRandomForestClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "HashingRandomForestClassifier"
]
HashingKNeighborsClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "HashingKNeighborsClassifier"
]
HashingDecisionTreeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "HashingDecisionTreeClassifier"
]
HashingExtraTreesClassifier = _PRECOMPOSED_CLASSICAL_CLASSES[
    "HashingExtraTreesClassifier"
]
HashingRidgeClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["HashingRidgeClassifier"]
HashingAdaBoostClassifier = _PRECOMPOSED_CLASSICAL_CLASSES["HashingAdaBoostClassifier"]


def precomposed_classical_wrapper_names() -> tuple[str, ...]:
    """Return the 36 generated wrapper class names in catalog order."""

    return tuple(_PRECOMPOSED_CLASSICAL_CLASSES.keys())


def register_precomposed_classical_wrappers() -> dict[str, object]:
    """Provide explicit entry-point provenance for the 36 precomposed wrappers.

    The wrappers register at module import time, so importing this module is the
    sole prerequisite. This function exists to make that intent explicit at the
    call site (the dilution experiment common module) and to return a provenance
    record the inventory serializer embeds in its payload.

    Calling this function is idempotent: subsequent calls return the same
    provenance dict and do not re-register anything (Python's module cache makes
    the ``type(...)`` + ``@register_algorithm`` calls happen exactly once).
    """

    package_file = getattr(_hypergoal_sklearn, "__file__", None)
    package_root: str | None = None
    if isinstance(package_file, str):
        package_root = str(Path(package_file).resolve().parent)
    provenance: dict[str, object] = {
        "package": "hypergoal_sklearn",
        "module": __name__,
    }
    if package_root is not None:
        provenance["package_root"] = package_root
    return provenance


__all__ = [
    "TfidfLogisticRegression",
    "TfidfLinearSVC",
    "TfidfSGDClassifier",
    "TfidfPassiveAggressiveClassifier",
    "TfidfRandomForestClassifier",
    "TfidfKNeighborsClassifier",
    "TfidfMultinomialNB",
    "TfidfComplementNB",
    "TfidfBernoulliNB",
    "TfidfDecisionTreeClassifier",
    "TfidfExtraTreesClassifier",
    "TfidfRidgeClassifier",
    "TfidfAdaBoostClassifier",
    "CountLogisticRegression",
    "CountLinearSVC",
    "CountSGDClassifier",
    "CountPassiveAggressiveClassifier",
    "CountRandomForestClassifier",
    "CountKNeighborsClassifier",
    "CountMultinomialNB",
    "CountComplementNB",
    "CountBernoulliNB",
    "CountDecisionTreeClassifier",
    "CountExtraTreesClassifier",
    "CountRidgeClassifier",
    "CountAdaBoostClassifier",
    "HashingLogisticRegression",
    "HashingLinearSVC",
    "HashingSGDClassifier",
    "HashingPassiveAggressiveClassifier",
    "HashingRandomForestClassifier",
    "HashingKNeighborsClassifier",
    "HashingDecisionTreeClassifier",
    "HashingExtraTreesClassifier",
    "HashingRidgeClassifier",
    "HashingAdaBoostClassifier",
    "precomposed_classical_wrapper_names",
    "register_precomposed_classical_wrappers",
]
