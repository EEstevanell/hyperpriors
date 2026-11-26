from pathlib import Path
import inspect
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_import_hypergoal_sklearn_registers_algorithms() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry import get_algorithm

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    assert get_algorithm("StandardScaler") is not None
    assert get_algorithm("LogisticRegression") is not None
    assert get_algorithm("MinMaxScaler") is not None
    assert get_algorithm("PCA") is not None
    assert get_algorithm("KMeans") is not None
    assert get_algorithm("RandomForestRegressor") is not None
    assert get_algorithm("LinearSVC") is not None
    assert get_algorithm("CountVectorizer") is not None
    assert get_algorithm("HashingVectorizer") is not None
    assert get_algorithm("TfidfVectorizer") is not None
    assert get_algorithm("NltkPreprocessedVectorizer") is not None
    assert get_algorithm("CountVectorizerWithNltkPreprocessing") is None
    assert get_algorithm("TfidfVectorizerWithNltkPreprocessing") is None
    assert get_algorithm("CountVectorizerStateful") is None
    assert get_algorithm("SklearnStandardScaler") is None


def test_hypergoal_sklearn_registers_all_generated_wrappers() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)

    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn._generated import __all__ as generated_all

    missing = [name for name in generated_all if get_algorithm(name) is None]
    assert not missing, f"Generated sklearn wrappers missing in registry: {missing}"


def test_hypergoal_sklearn_builder_check_passes() -> None:
    pytest.importorskip("sklearn")

    result = subprocess.run(
        [sys.executable, "hypergoal_sklearn/build.py", "--check"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_generated_maxabsscaler_matches_active_sklearn_signature() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry
    from sklearn.preprocessing import MaxAbsScaler as SklearnMaxAbsScaler

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)

    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn._generated import MaxAbsScaler

    wrapper = MaxAbsScaler()
    sklearn_signature = inspect.signature(SklearnMaxAbsScaler)

    assert "clip" not in sklearn_signature.parameters
    assert wrapper._model_kwargs == {}


def test_generated_splinetransformer_matches_active_sklearn_signature() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry
    from sklearn.preprocessing import SplineTransformer as SklearnSplineTransformer

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)

    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn._generated import SplineTransformer

    wrapper = SplineTransformer()
    sklearn_signature = inspect.signature(SklearnSplineTransformer)

    assert "handle_missing" not in sklearn_signature.parameters
    assert "handle_missing" not in wrapper._model_kwargs


def test_regeneration_keeps_other_wrapper_surfaces_stable() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)

    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn import _generated

    bagging_classifier_params = inspect.signature(
        _generated.BaggingClassifier
    ).parameters
    bagging_regressor_params = inspect.signature(_generated.BaggingRegressor).parameters
    logistic_params = inspect.signature(_generated.LogisticRegression).parameters

    assert "max_samples" not in bagging_classifier_params
    assert "max_samples" not in bagging_regressor_params
    assert "l1_ratio" in logistic_params
    assert "intercept_scaling" not in logistic_params
    assert "solver" not in logistic_params
    assert "max_iter" not in logistic_params
    assert "QuadraticDiscriminantAnalysis" not in _generated.__all__


def test_generated_sklearn_wrappers_construct_with_default_parameters() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)

    import hypergoal_sklearn  # noqa: F401
    from hypergoal_sklearn import _generated

    constructed = []
    for wrapper_name in _generated.__all__:
        wrapper_cls = getattr(_generated, wrapper_name)
        wrapper_cls()
        constructed.append(wrapper_name)

    assert constructed


def test_import_nltk_and_sklearn_contribs_together() -> None:
    pytest.importorskip("nltk")
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name.startswith("hypergoal_nltk") or name.startswith("hypergoal_sklearn"):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401
    import hypergoal_sklearn  # noqa: F401


def test_generated_vectorizer_stateful_train_eval_cycle() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    vectorizer_cls = get_algorithm("TfidfVectorizer")
    assert vectorizer_cls is not None

    vectorizer = vectorizer_cls()
    docs = [
        "HyperGOAL vectorizer generation test",
        "Generated wrappers must stay deterministic",
        "Stateful mode should fit in train then transform in eval",
    ]
    train_out = vectorizer.run(docs)
    assert len(train_out) == len(docs)

    vectorizer.eval()
    eval_out = vectorizer.run(docs)
    assert len(eval_out) == len(docs)

    vectorizer.reset()
    retrain_out = vectorizer.run(docs)
    assert len(retrain_out) == len(docs)


def test_generated_vectorizer_keeps_constructor_and_model_kwargs_distinct() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    from hypergoal_sklearn._generated import CountVectorizer, TfidfVectorizer

    count = CountVectorizer(ngram_range="bigram", lowercase=False)
    tfidf = TfidfVectorizer(ngram_range="trigram", sublinear_tf=True)

    assert count._constructor_kwargs["ngram_range"] == "bigram"
    assert count._model_kwargs["ngram_range"] == (1, 2)
    assert count._constructor_kwargs["lowercase"] is False
    assert count._model_kwargs["lowercase"] is False

    assert tfidf._constructor_kwargs["ngram_range"] == "trigram"
    assert tfidf._model_kwargs["ngram_range"] == (1, 3)
    assert tfidf._constructor_kwargs["sublinear_tf"] is True
    assert tfidf._model_kwargs["sublinear_tf"] is True


def test_generated_vectorizer_reset_rebuilds_estimator_from_normalized_model_kwargs() -> (
    None
):
    pytest.importorskip("sklearn")

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    from hypergoal_sklearn._generated import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range="bigram")
    original_model = vectorizer._model

    vectorizer.reset()

    assert vectorizer._model is not original_model
    assert vectorizer._constructor_kwargs["ngram_range"] == "bigram"
    assert vectorizer._model_kwargs["ngram_range"] == (1, 2)
    assert getattr(vectorizer._model, "ngram_range") == (1, 2)


def test_manual_nltk_preprocessed_vectorizer_train_eval_cycle() -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("nltk")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name.startswith("hypergoal_sklearn") or name.startswith("hypergoal_nltk"):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401
    import hypergoal_sklearn  # noqa: F401

    vectorizer_cls = get_algorithm("NltkPreprocessedVectorizer")
    inner_vectorizer_cls = get_algorithm("TfidfVectorizer")
    tokenizer_cls = get_algorithm("ToktokTokenizer")
    normalizer_cls = get_algorithm("PorterStemmer")
    stopwords_cls = get_algorithm("StopwordRemover")
    assert vectorizer_cls is not None
    assert inner_vectorizer_cls is not None
    assert tokenizer_cls is not None
    assert normalizer_cls is not None
    assert stopwords_cls is not None

    vectorizer = vectorizer_cls(
        inner_tokenizer=tokenizer_cls(),
        inner_normalizer=normalizer_cls(),
        inner_stopwords=stopwords_cls(),
        inner_vectorizer=inner_vectorizer_cls(),
        use_normalizer=True,
        remove_stopwords=False,
    )
    docs = [
        "HyperGOAL combines nltk and sklearn wrappers",
        "Tokenization and stemming should happen before tfidf",
        "Composite wrappers should be deterministic",
    ]

    train_out = vectorizer.run(docs)
    assert len(train_out) == len(docs)

    vectorizer.eval()
    eval_out = vectorizer.run(docs)
    assert len(eval_out) == len(docs)


def test_manual_nltk_preprocessed_vectorizer_cfg_sampling_uses_dynamic_inner_algorithms() -> (
    None
):
    pytest.importorskip("sklearn")
    pytest.importorskip("nltk")

    from hypergoal.core.grammar import generate_cfg
    from hypergoal.core.registry import filter_algorithms, get_algorithm
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.optimization.sampling.sampler import Sampler

    clear_registry()
    for name in list(sys.modules):
        if name.startswith("hypergoal_sklearn") or name.startswith("hypergoal_nltk"):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401
    import hypergoal_sklearn  # noqa: F401

    wrapper_cls = get_algorithm("NltkPreprocessedVectorizer")
    assert wrapper_cls is not None

    registry = filter_algorithms(tags={"sklearn"}) + filter_algorithms(tags={"nltk"})
    grammar = generate_cfg(wrapper_cls, registry=registry)
    sampled = grammar.sample(sampler=Sampler(random_state=0), max_iterations=100)

    assert isinstance(sampled, wrapper_cls)
    assert sampled.inner_tokenizer is not None
    assert sampled.inner_normalizer is not None
    assert sampled.inner_stopwords is not None
    assert sampled.inner_vectorizer is not None


def test_hypergoal_sklearn_discovery_finds_candidate_wrappers() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._utils import discover_wrapper_specs

    discovered = discover_wrapper_specs(max_wrappers=None)
    assert discovered
    assert any(not spec.class_name.startswith("Sklearn") for spec in discovered)
    assert len({spec.class_name for spec in discovered}) == len(discovered)
    run_kinds = {spec.run_kind for spec in discovered}
    assert "classifier_stateful" in run_kinds
    assert "regressor_stateful" in run_kinds
    assert "cluster" in run_kinds
    assert "transformer_stateful" in run_kinds
    assert "text_vectorizer_stateful" in run_kinds
    assert all(not spec.class_name.endswith("Stateful") for spec in discovered)


def test_generated_classifier_does_not_refit_in_eval_mode() -> None:
    pytest.importorskip("sklearn")

    import numpy as np

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    classifier_cls = get_algorithm("KNeighborsClassifier")
    assert classifier_cls is not None

    classifier = classifier_cls(n_neighbors=1)
    X = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    y_train = ["neg", "pos", "pos", "neg"]
    y_alt = ["pos", "neg", "neg", "pos"]

    pred_train = list(classifier.run(X, y_train))
    classifier.eval()
    pred_eval = list(classifier.run(X, y_alt))

    assert pred_eval == pred_train


def test_hypergoal_sklearn_discovery_extracts_tunable_params() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._utils import discover_wrapper_specs

    discovered = discover_wrapper_specs(max_wrappers=64)
    discovered_with_params = [
        spec
        for spec in discovered
        if spec.params and not spec.class_name.startswith("Sklearn")
    ]
    assert discovered_with_params

    ada_boost = next(
        (spec for spec in discovered if spec.class_name == "AdaBoostClassifier"),
        None,
    )
    assert ada_boost is not None

    param_by_name = {param.name: param for param in ada_boost.params}
    assert "n_estimators" in param_by_name
    assert param_by_name["n_estimators"].annotation.startswith("DiscreteValue(")


def test_hypergoal_sklearn_problematic_discovered_params_are_curated() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._utils import discover_wrapper_specs

    discovered = discover_wrapper_specs(max_wrappers=None)
    by_name = {spec.class_name: spec for spec in discovered}

    pca = by_name.get("PCA")
    assert pca is not None
    pca_params = {param.name: param for param in pca.params}
    assert "n_components" in pca_params
    assert pca_params["n_components"].annotation == 'CategoricalValue("mle", None)'
    assert pca_params["n_components"].default == "None"
    assert "iterated_power" not in pca_params

    ridge = by_name.get("Ridge")
    assert ridge is not None
    ridge_params = {param.name: param for param in ridge.params}
    assert "max_iter" not in ridge_params

    logistic = by_name.get("LogisticRegression")
    assert logistic is not None
    logistic_params = {param.name: param for param in logistic.params}
    assert "penalty" in logistic_params
    assert logistic_params["penalty"].annotation == 'CategoricalValue("l2", None)'
    assert logistic_params["penalty"].default == '"l2"'

    count_vectorizer = by_name.get("CountVectorizer")
    assert count_vectorizer is not None
    count_params = {param.name: param for param in count_vectorizer.params}
    assert "input" not in count_params
    assert "tokenizer" not in count_params
    assert "stop_words" in count_params
    assert count_params["stop_words"].annotation == 'CategoricalValue("english", None)'
    assert count_params["stop_words"].default == "None"

    tfidf_vectorizer = by_name.get("TfidfVectorizer")
    assert tfidf_vectorizer is not None
    tfidf_params = {param.name: param for param in tfidf_vectorizer.params}
    assert "input" not in tfidf_params
    assert "tokenizer" not in tfidf_params
    assert "stop_words" in tfidf_params
    assert tfidf_params["stop_words"].annotation == 'CategoricalValue("english", None)'
    assert tfidf_params["stop_words"].default == "None"

    hashing_vectorizer = by_name.get("HashingVectorizer")
    assert hashing_vectorizer is not None
    hashing_params = {param.name: param for param in hashing_vectorizer.params}
    assert "input" not in hashing_params
    assert "tokenizer" not in hashing_params
    assert "stop_words" in hashing_params
    assert (
        hashing_params["stop_words"].annotation == 'CategoricalValue("english", None)'
    )
    assert hashing_params["stop_words"].default == "None"

    radius_classifier = by_name.get("RadiusNeighborsClassifier")
    assert radius_classifier is not None
    radius_classifier_params = {param.name: param for param in radius_classifier.params}
    if "metric" in radius_classifier_params:
        assert "nonzero" not in radius_classifier_params["metric"].annotation

    radius_regressor = by_name.get("RadiusNeighborsRegressor")
    assert radius_regressor is not None
    radius_regressor_params = {param.name: param for param in radius_regressor.params}
    if "metric" in radius_regressor_params:
        assert "nonzero" not in radius_regressor_params["metric"].annotation

    ordinal_encoder = by_name.get("OrdinalEncoder")
    assert ordinal_encoder is not None
    ordinal_encoder_params = {param.name: param for param in ordinal_encoder.params}
    assert "unknown_value" not in ordinal_encoder_params

    lda = by_name.get("LinearDiscriminantAnalysis")
    assert lda is not None
    lda_params = {param.name: param for param in lda.params}
    assert "shrinkage" not in lda_params
    assert "covariance_estimator" not in lda_params

    mlp_classifier = by_name.get("MLPClassifier")
    assert mlp_classifier is not None
    mlp_classifier_params = {param.name: param for param in mlp_classifier.params}
    assert "batch_size" not in mlp_classifier_params

    mlp_regressor = by_name.get("MLPRegressor")
    assert mlp_regressor is not None
    mlp_regressor_params = {param.name: param for param in mlp_regressor.params}
    assert "batch_size" not in mlp_regressor_params

    variance_threshold = by_name.get("VarianceThreshold")
    assert variance_threshold is not None
    variance_threshold_params = {
        param.name: param for param in variance_threshold.params
    }
    assert "threshold" in variance_threshold_params
    threshold_annotation = variance_threshold_params["threshold"].annotation
    assert threshold_annotation.startswith("ContinuousValue(")
    assert "-1.0" not in threshold_annotation

    power_transformer = by_name.get("PowerTransformer")
    assert power_transformer is not None
    power_transformer_params = {param.name: param for param in power_transformer.params}
    assert "method" not in power_transformer_params


def test_generated_sklearn_surface_uses_canonical_names_only() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._generated import __all__ as generated_all

    assert all(not name.startswith("Sklearn") for name in generated_all)
    assert all(not name.endswith("Stateful") for name in generated_all)


def test_generated_pca_keeps_iterated_power_fixed_to_sklearn_default() -> None:
    pytest.importorskip("sklearn")

    import hypergoal_sklearn

    signature = inspect.signature(hypergoal_sklearn.PCA.__init__)
    assert "iterated_power" not in signature.parameters


def test_generated_sklearn_categorical_defaults_are_in_options() -> None:
    pytest.importorskip("sklearn")

    import hypergoal_sklearn
    from hypergoal_sklearn._generated import __all__ as generated_all

    for wrapper_name in generated_all:
        wrapper_cls = getattr(hypergoal_sklearn, wrapper_name)
        signature = inspect.signature(wrapper_cls.__init__)
        for parameter in signature.parameters.values():
            annotation = parameter.annotation
            if not isinstance(annotation, str):
                continue
            if not annotation.startswith("CategoricalValue("):
                continue

            namespace = {
                "CategoricalValue": lambda *args: args,
                "DiscreteValue": lambda *args: ("DiscreteValue", args),
                "ContinuousValue": lambda *args: ("ContinuousValue", args),
                "BooleanValue": lambda *args: ("BooleanValue", args),
            }
            options = eval(annotation, {"__builtins__": {}}, namespace)  # noqa: S307
            assert parameter.default in options
            assert all(
                not (
                    isinstance(option, str)
                    and (
                        "deprecated" in option.lower()
                        or any(char.isspace() for char in option)
                        or len(option) > 40
                    )
                )
                for option in options
            )


def test_sklearn_refined_transformer_output_types() -> None:
    pytest.importorskip("sklearn")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.types import (
        ExpandedFeatureMatrix,
        ReducedDimensionalityMatrix,
        SelectedFeatureMatrix,
    )

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)
    import hypergoal_sklearn  # noqa: F401

    pca = get_algorithm("PCA")
    variance_threshold = get_algorithm("VarianceThreshold")
    poly = get_algorithm("PolynomialFeatures")

    assert pca is not None
    assert variance_threshold is not None
    assert poly is not None

    assert issubclass(pca.output_type(), ReducedDimensionalityMatrix)
    assert issubclass(variance_threshold.output_type(), SelectedFeatureMatrix)
    assert issubclass(poly.output_type(), ExpandedFeatureMatrix)


def test_ngram_range_from_label_maps_labels_correctly() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._manual import ngram_range_from_label

    assert ngram_range_from_label("unigram") == (1, 1)
    assert ngram_range_from_label("bigram") == (1, 2)
    assert ngram_range_from_label("trigram") == (1, 3)


def test_ngram_range_from_label_raises_on_unknown_label() -> None:
    pytest.importorskip("sklearn")

    from hypergoal_sklearn._manual import ngram_range_from_label

    with pytest.raises(ValueError, match="Unknown ngram_range label"):
        ngram_range_from_label("fourgram")


def test_tfidfvectorizer_and_countvectorizer_expose_new_params() -> None:
    """TfidfVectorizer must expose use_idf, sublinear_tf, ngram_range, min_df,
    max_features; CountVectorizer must expose ngram_range, min_df, max_features."""
    pytest.importorskip("sklearn")

    import inspect
    from hypergoal_sklearn._generated import (
        TfidfVectorizer,
        CountVectorizer,
    )

    tfidf_params = set(inspect.signature(TfidfVectorizer.__init__).parameters)
    cv_params = set(inspect.signature(CountVectorizer.__init__).parameters)

    for param in ("use_idf", "sublinear_tf", "ngram_range", "min_df", "max_features"):
        assert param in tfidf_params, f"TfidfVectorizer missing param: {param}"

    for param in ("ngram_range", "min_df", "max_features"):
        assert param in cv_params, f"CountVectorizer missing param: {param}"
