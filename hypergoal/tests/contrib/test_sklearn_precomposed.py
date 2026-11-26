"""Focused tests for the precomposed-classical wrapper catalog.

These tests assert the explicit isolation contract:

- The 36 wrappers register only via ``register_precomposed_classical_wrappers``
  (not by importing ``hypergoal_sklearn`` alone).
- Every wrapper carries the ``precomposed-classical`` tag and *only* that tag —
  no ``sklearn`` / ``vectorizer`` / ``classifier`` / ``encoder-classifier`` /
  ``finetune`` / ``stateful`` / ``pipeline-aware`` / ``text-generation`` tag may
  leak.
- The merged ``__init__`` signature is the union of the vectorizer and
  classifier source signatures, with the documented classifier-side rename for
  the one real collision (``max_features``).
- ``run`` smoke-trains on a tiny synthetic dataset, ``reset`` re-instantiates
  both sub-estimators, and ``normalize_replay_params`` round-trips ``ngram_range``
  labels for Tfidf-/Count-paired wrappers.
- ``register_precomposed_classical_wrappers`` is idempotent.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest


def _reset_hypergoal_sklearn_state() -> None:
    """Re-import ``hypergoal_sklearn`` cleanly so each test owns its registry view."""

    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    for name in list(sys.modules):
        if name == "hypergoal_sklearn" or name.startswith("hypergoal_sklearn."):
            sys.modules.pop(name, None)


def _import_precomposed_module():
    import hypergoal_sklearn  # noqa: F401  (ensure base wrappers load first)
    import hypergoal_sklearn._precomposed as module

    return module


def _expected_wrapper_names() -> tuple[str, ...]:
    return (
        # Tfidf × 13 classifiers (NearestCentroid excluded — sklearn segfault on sparse)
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
        # Count × 13 classifiers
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
        # Hashing × 10 classifiers (NB + NearestCentroid excluded)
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
    )


def test_importing_hypergoal_sklearn_does_not_register_precomposed_wrappers() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    import hypergoal_sklearn  # noqa: F401

    from hypergoal.core.registry import get_registry

    leaked = sorted(
        entry.name
        for entry in get_registry().values()
        if "precomposed-classical" in entry.tags
    )
    assert leaked == [], (
        "Importing hypergoal_sklearn must not register precomposed-classical "
        f"wrappers, but found: {leaked}"
    )


def test_register_precomposed_classical_wrappers_yields_36_entries() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    provenance = module.register_precomposed_classical_wrappers()

    from hypergoal.core.registry import get_registry

    entries = [
        entry
        for entry in get_registry().values()
        if "precomposed-classical" in entry.tags
    ]
    names = sorted(entry.name for entry in entries)
    assert names == sorted(_expected_wrapper_names())
    assert len(entries) == 36
    assert provenance["package"] == "hypergoal_sklearn"
    assert provenance["module"] == "hypergoal_sklearn._precomposed"
    assert "package_root" in provenance


def test_precomposed_wrappers_carry_only_precomposed_classical_tag() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    module.register_precomposed_classical_wrappers()

    from hypergoal.core.registry import get_registry

    forbidden = frozenset(
        {
            "sklearn",
            "nltk",
            "encoder-classifier",
            "finetune",
            "vectorizer",
            "classifier",
            "pipeline-aware",
            "stateful",
            "text-generation",
            "text-generation-conditional",
        }
    )
    for entry in get_registry().values():
        if "precomposed-classical" not in entry.tags:
            continue
        assert entry.tags == frozenset({"precomposed-classical"}), (
            f"{entry.name} must carry only the precomposed-classical tag, "
            f"found {sorted(entry.tags)}."
        )
        assert not (entry.tags & forbidden), (
            f"{entry.name} unexpectedly carries forbidden tag(s): "
            f"{sorted(entry.tags & forbidden)}"
        )


def test_each_wrapper_init_signature_is_union_of_components() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    from hypergoal_sklearn._generated import (
        AdaBoostClassifier,
        BernoulliNB,
        ComplementNB,
        CountVectorizer,
        DecisionTreeClassifier,
        ExtraTreesClassifier,
        HashingVectorizer,
        KNeighborsClassifier,
        LinearSVC,
        LogisticRegression,
        MultinomialNB,
        PassiveAggressiveClassifier,
        RandomForestClassifier,
        RidgeClassifier,
        SGDClassifier,
        TfidfVectorizer,
    )

    vec_wrappers = {
        "Tfidf": TfidfVectorizer,
        "Count": CountVectorizer,
        "Hashing": HashingVectorizer,
    }
    clf_wrappers = {
        "LogisticRegression": LogisticRegression,
        "LinearSVC": LinearSVC,
        "SGDClassifier": SGDClassifier,
        "PassiveAggressiveClassifier": PassiveAggressiveClassifier,
        "RandomForestClassifier": RandomForestClassifier,
        "KNeighborsClassifier": KNeighborsClassifier,
        "MultinomialNB": MultinomialNB,
        "ComplementNB": ComplementNB,
        "BernoulliNB": BernoulliNB,
        "DecisionTreeClassifier": DecisionTreeClassifier,
        "ExtraTreesClassifier": ExtraTreesClassifier,
        "RidgeClassifier": RidgeClassifier,
        "AdaBoostClassifier": AdaBoostClassifier,
    }

    def vec_clf_split(wrapper_name: str) -> tuple[type, type]:
        for vec_name, vec_cls in vec_wrappers.items():
            if wrapper_name.startswith(vec_name):
                clf_name = wrapper_name[len(vec_name) :]
                return vec_cls, clf_wrappers[clf_name]
        raise AssertionError(f"unknown wrapper name {wrapper_name!r}")

    for wrapper_name in _expected_wrapper_names():
        cls = getattr(module, wrapper_name)
        vec_cls, clf_cls = vec_clf_split(wrapper_name)
        vec_params = {
            name
            for name in inspect.signature(vec_cls.__init__).parameters
            if name != "self"
        }
        clf_params = {
            name
            for name in inspect.signature(clf_cls.__init__).parameters
            if name != "self"
        }
        merged = {
            name
            for name in inspect.signature(cls.__init__).parameters
            if name != "self"
        }
        expected: set[str] = set(vec_params)
        collisions = vec_params & clf_params
        for name in clf_params:
            if name in collisions:
                expected.add(f"classifier_{name}")
            else:
                expected.add(name)
        assert merged == expected, (
            f"{wrapper_name}: merged signature {merged} != expected {expected}; "
            f"collisions={collisions}"
        )


def test_collision_rename_is_max_features_for_random_forest_pairs() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    # All three tree-based classifiers (RF, ExtraTrees, DecisionTree) declare a
    # ``max_features`` parameter that collides with the vectorizer's vocab-cap
    # ``max_features``. Each Tfidf-/Count-paired wrapper must surface both, with
    # the classifier side renamed to ``classifier_max_features``.
    for wrapper_name in (
        "TfidfRandomForestClassifier",
        "CountRandomForestClassifier",
        "TfidfDecisionTreeClassifier",
        "CountDecisionTreeClassifier",
        "TfidfExtraTreesClassifier",
        "CountExtraTreesClassifier",
    ):
        cls = getattr(module, wrapper_name)
        params = inspect.signature(cls.__init__).parameters
        assert (
            "max_features" in params
        ), f"{wrapper_name}: vectorizer-side max_features must be preserved"
        assert "classifier_max_features" in params, (
            f"{wrapper_name}: classifier-side max_features must be renamed to "
            "classifier_max_features"
        )
        # Vectorizer-side annotation is the vocab-cap DiscreteValue.
        vec_annotation = params["max_features"].annotation
        assert type(vec_annotation).__name__ == "DiscreteValue"
        # Classifier-side annotation belongs to a different value family.
        # (RF/ET use CategoricalValue("sqrt","log2"); DT uses CategoricalValue("sqrt","log2",None).)
        clf_annotation = params["classifier_max_features"].annotation
        assert clf_annotation is not vec_annotation

    # Hashing-paired tree wrappers have no collision (Hashing has no max_features).
    for wrapper_name in (
        "HashingRandomForestClassifier",
        "HashingDecisionTreeClassifier",
        "HashingExtraTreesClassifier",
    ):
        cls = getattr(module, wrapper_name)
        params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        assert "max_features" in params
        assert "classifier_max_features" not in params


def test_merged_parameters_preserve_typed_default_annotations() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    tfidf_logreg = module.TfidfLogisticRegression
    params = inspect.signature(tfidf_logreg.__init__).parameters

    max_df_ann = params["max_df"].annotation
    assert type(max_df_ann).__name__ == "ContinuousValue"
    assert getattr(max_df_ann, "min", None) == 0.1
    assert getattr(max_df_ann, "max", None) == 1.0

    c_ann = params["C"].annotation
    assert type(c_ann).__name__ == "ContinuousValue"
    assert getattr(c_ann, "min", None) == 0.1
    assert getattr(c_ann, "max", None) == 10.0


def test_run_smoke_trains_and_predicts_for_all_wrappers() -> None:
    """Every wrapper must successfully fit + predict on a tiny balanced corpus.

    This is the explicit SLURM-readiness gate: if any of the 36 precomposed
    wrappers cannot train + predict + reset on synthetic data here, the
    corresponding combination will fail on the cluster.
    """

    pytest.importorskip("sklearn")

    import numpy as np

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    module.register_precomposed_classical_wrappers()

    rng = np.random.default_rng(42)
    pool_a = ["good movie great acting wonderful plot enjoyable storyline"] * 16
    pool_b = ["bad film terrible acting awful plot dull storyline boring"] * 16
    docs = pool_a + pool_b
    labels = np.array([1] * 16 + [0] * 16)
    perm = rng.permutation(len(docs))
    docs = [docs[i] for i in perm]
    labels = labels[perm]

    failures: list[tuple[str, str, str]] = []
    wrapper_names = module.precomposed_classical_wrapper_names()
    assert (
        len(wrapper_names) == 36
    ), f"Expected 36 precomposed wrappers, found {len(wrapper_names)}."
    for wrapper_name in wrapper_names:
        cls = getattr(module, wrapper_name)
        try:
            instance = cls()
            predictions = np.asarray(instance.run(docs, labels))
            assert predictions.shape == (len(docs),)
            assert set(predictions.tolist()).issubset({0, 1})
            instance.eval()
            eval_predictions = np.asarray(instance.run(docs, labels))
            assert eval_predictions.shape == (len(docs),)
            instance.reset()
            assert instance._mode == "train"
        except Exception as exc:  # noqa: BLE001
            failures.append((wrapper_name, type(exc).__name__, str(exc)[:200]))

    assert not failures, (
        "Precomposed wrappers that failed the smoke train+predict+reset cycle:\n"
        + "\n".join(f"  - {n}: {t}: {m}" for n, t, m in failures)
    )


def test_classifier_max_features_rename_dispatches_to_sklearn_classifier() -> None:
    """The RF pairs must route ``classifier_max_features`` to the classifier and
    keep the vectorizer's own ``max_features`` independent.

    A regression here would silently corrupt the classifier configuration on the
    cluster (the sklearn RandomForestClassifier would either crash on a wrong
    type or use the wrong feature-subset strategy).
    """

    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    module.register_precomposed_classical_wrappers()

    for wrapper_name, vec_max_features in (
        ("TfidfRandomForestClassifier", 7500),
        ("CountRandomForestClassifier", 7500),
    ):
        cls = getattr(module, wrapper_name)
        instance = cls(max_features=vec_max_features, classifier_max_features="log2")
        # Vectorizer gets the integer vocabulary cap.
        assert instance._vectorizer_kwargs["max_features"] == vec_max_features
        assert instance._vectorizer.max_features == vec_max_features
        # Classifier gets the categorical split selector.
        assert instance._classifier_kwargs["max_features"] == "log2"
        assert instance._classifier.max_features == "log2"
        # Replay payload preserves both, with the renamed key intact.
        assert instance._constructor_kwargs["max_features"] == vec_max_features
        assert instance._constructor_kwargs["classifier_max_features"] == "log2"


def test_reset_reinstantiates_both_subestimators() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    wrapper = module.TfidfLogisticRegression()
    original_vectorizer = wrapper._vectorizer
    original_classifier = wrapper._classifier

    docs = ["alpha beta gamma"] * 4 + ["delta epsilon zeta"] * 4
    labels = [1] * 4 + [0] * 4
    wrapper.run(docs, labels)
    wrapper.reset()
    assert wrapper._mode == "train"
    assert wrapper._vectorizer is not original_vectorizer
    assert wrapper._classifier is not original_classifier


def test_ngram_range_label_materializes_for_tfidf_pair() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    instance = module.TfidfLogisticRegression(ngram_range="bigram")
    assert instance._vectorizer_kwargs["ngram_range"] == (1, 2)
    # Unmaterialized label survives in constructor_kwargs for replay.
    assert instance._constructor_kwargs["ngram_range"] == "bigram"


def test_ngram_range_label_materializes_for_count_pair() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    instance = module.CountLogisticRegression(ngram_range="trigram")
    assert instance._vectorizer_kwargs["ngram_range"] == (1, 3)
    assert instance._constructor_kwargs["ngram_range"] == "trigram"


def test_normalize_replay_params_normalizes_legacy_ngram_range_for_tfidf_pair() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    normalized, actions = module.TfidfLogisticRegression.normalize_replay_params(
        {"ngram_range": [1, 2]},
        field="params",
    )
    assert normalized["ngram_range"] == "bigram"
    assert any(
        action.get("kind") == "legacy_vectorizer_ngram_range_list" for action in actions
    )


def test_hashing_wrappers_do_not_expose_normalize_replay_params() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()

    hashing_sgd = module.HashingSGDClassifier
    # The hashing-paired wrappers inherit the AlgorithmBase default, which is a
    # passthrough — not the ngram-range normalizer. Verify by calling it with
    # arbitrary input and confirming no actions are emitted.
    normalized, actions = hashing_sgd.normalize_replay_params(
        {"alpha": 0.5},
        field="params",
    )
    assert normalized == {"alpha": 0.5}
    assert actions == []


def test_dynamically_generated_classes_pickle_cleanly_in_same_process() -> None:
    """The factory builds classes at module-import time via ``type(name, bases, ns)``.

    Pickle resolves classes by ``(module, qualname)`` attribute lookup. The factory
    sets both fields and exposes each class as a module-level attribute so this
    works — but the lookup must round-trip, otherwise HyperGOAL's process-pool
    evaluator will fail to serialize fitted pipelines on the SLURM worker.
    """

    pytest.importorskip("sklearn")

    import pickle

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    module.register_precomposed_classical_wrappers()

    for wrapper_name in (
        "TfidfLogisticRegression",
        "CountRandomForestClassifier",
        "HashingSGDClassifier",
        "TfidfMultinomialNB",
    ):
        cls = getattr(module, wrapper_name)
        # __module__ / __qualname__ must resolve back to the same class object.
        assert cls.__module__ == "hypergoal_sklearn._precomposed"
        assert cls.__qualname__ == wrapper_name
        assert getattr(module, cls.__qualname__) is cls
        # Pickling the class itself must succeed and round-trip identity.
        restored_cls = pickle.loads(pickle.dumps(cls))
        assert restored_cls is cls, (
            f"{wrapper_name}: pickle.loads(dumps(cls)) is not the original class — "
            "this would break HyperGOAL's evaluator subprocess pipeline pickling."
        )


def test_fitted_instances_pickle_round_trip_across_fresh_python_process(
    tmp_path: Path,
) -> None:
    """Cross-process pickle is the gold-standard test for HyperGOAL's evaluator.

    HyperGOAL fits pipelines in subprocess workers under a memory limit. The
    pipeline is pickled into the worker and back. If the dynamically-generated
    precomposed-classical class cannot round-trip through a fresh interpreter
    that has never imported ``_precomposed``, SLURM jobs will fail on the first
    evaluation. This test reproduces that scenario end-to-end.
    """

    pytest.importorskip("sklearn")

    import base64
    import json
    import pickle
    import subprocess
    import sys
    import textwrap

    import numpy as np

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    module.register_precomposed_classical_wrappers()

    rng = np.random.default_rng(0)
    pool_a = ["good film great acting wonderful enjoyable storyline"] * 12
    pool_b = ["bad movie terrible plot dull boring acting"] * 12
    docs = pool_a + pool_b
    labels = np.array([1] * 12 + [0] * 12)
    perm = rng.permutation(len(docs))
    docs = [docs[i] for i in perm]
    labels = labels[perm]

    payloads: dict[str, str] = {}
    for wrapper_name in (
        "TfidfLogisticRegression",
        "CountRandomForestClassifier",
        "HashingSGDClassifier",
        "TfidfMultinomialNB",
    ):
        cls = getattr(module, wrapper_name)
        instance = cls()
        instance.run(docs, labels)
        payloads[wrapper_name] = base64.b64encode(pickle.dumps(instance)).decode()

    payload_path = tmp_path / "payloads.json"
    payload_path.write_text(json.dumps(payloads), encoding="utf-8")

    worker_script = textwrap.dedent(
        """
        import base64, json, pickle, sys
        import numpy as np

        # Pre-condition: the worker must NOT have _precomposed pre-loaded.
        assert "hypergoal_sklearn._precomposed" not in sys.modules, (
            "Test invariant broken: worker started with _precomposed pre-imported."
        )

        payloads = json.load(open(sys.argv[1]))
        docs = ["good film great acting wonderful enjoyable storyline"] * 12 + \\
               ["bad movie terrible plot dull boring acting"] * 12
        labels = np.array([1] * 12 + [0] * 12)

        report = {}
        for name, b64 in payloads.items():
            instance = pickle.loads(base64.b64decode(b64))
            cls = type(instance)
            instance.eval()
            preds = np.asarray(instance.run(docs, labels))
            report[name] = {
                "class_module": cls.__module__,
                "class_qualname": cls.__qualname__,
                "pred_shape": list(preds.shape),
                "pred_dtype": str(preds.dtype),
            }
        print(json.dumps(report))
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", worker_script, str(payload_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"Subprocess unpickle failed: stdout={completed.stdout!r} "
        f"stderr={completed.stderr!r}"
    )
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    for wrapper_name, info in report.items():
        assert info["class_module"] == "hypergoal_sklearn._precomposed", wrapper_name
        assert info["class_qualname"] == wrapper_name, wrapper_name
        assert info["pred_shape"] == [24], (wrapper_name, info)


def test_register_precomposed_classical_wrappers_is_idempotent() -> None:
    pytest.importorskip("sklearn")

    _reset_hypergoal_sklearn_state()
    module = _import_precomposed_module()
    first = module.register_precomposed_classical_wrappers()
    second = module.register_precomposed_classical_wrappers()
    assert first == second

    from hypergoal.core.registry import get_registry

    precomposed = [
        entry
        for entry in get_registry().values()
        if "precomposed-classical" in entry.tags
    ]
    assert len(precomposed) == 36
