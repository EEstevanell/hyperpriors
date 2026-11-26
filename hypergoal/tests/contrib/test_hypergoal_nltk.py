from __future__ import annotations

import inspect
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_hypergoal_nltk_builder_check_passes() -> None:
    result = subprocess.run(
        [sys.executable, "hypergoal_nltk/build.py", "--check"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_hypergoal_nltk_discovery_finds_candidate_wrappers() -> None:
    pytest.importorskip("nltk")

    from hypergoal_nltk._utils import discover_wrapper_specs

    discovered = discover_wrapper_specs(max_wrappers=128)
    assert discovered
    assert len({spec.class_name for spec in discovered}) == len(discovered)
    run_kinds = {spec.run_kind for spec in discovered}
    assert {"stemmer", "lemmatizer"} & run_kinds
    assert {"tokenizer_word", "tokenizer_sentence"} & run_kinds
    assert "trainable_tagger" in run_kinds
    assert all(
        not spec.class_name.startswith(("Sklearn", "Nltk")) for spec in discovered
    )
    assert all(not spec.class_name.endswith("Stateful") for spec in discovered)


def test_hypergoal_nltk_discovery_extracts_tunable_params() -> None:
    pytest.importorskip("nltk")

    from hypergoal_nltk._utils import CURATED_WRAPPERS, discover_wrapper_specs

    discovered = discover_wrapper_specs(max_wrappers=256)
    curated_names = {spec.class_name for spec in CURATED_WRAPPERS}
    dynamic_with_params = [
        spec
        for spec in discovered
        if spec.class_name not in curated_names and len(spec.params) > 0
    ]
    assert dynamic_with_params

    banned = {
        "train",
        "model",
        "backoff",
        "classifier",
        "classifier_builder",
        "feature_detector",
        "lang_vars",
        "token_cls",
        "train_text",
        "mwes",
        "rule_tuple",
        "unk",
        "verbose",
    }
    for spec in discovered:
        names = {param.name for param in spec.params}
        assert names.isdisjoint(banned)


def test_generated_nltk_categorical_defaults_are_in_options() -> None:
    pytest.importorskip("nltk")

    import hypergoal_nltk
    from hypergoal_nltk._generated import __all__ as generated_all

    for wrapper_name in generated_all:
        wrapper_cls = getattr(hypergoal_nltk, wrapper_name)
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


def test_hypergoal_nltk_generated_surface_uses_canonical_names_only() -> None:
    pytest.importorskip("nltk")

    from hypergoal_nltk._generated import __all__ as generated_all

    assert all(not name.startswith(("Sklearn", "Nltk")) for name in generated_all)
    assert all(not name.endswith("Stateful") for name in generated_all)


def test_import_hypergoal_nltk_registers_algorithms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nltk")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    monkeypatch.setenv("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "0")

    for name in list(sys.modules):
        if name == "hypergoal_nltk" or name.startswith("hypergoal_nltk."):
            sys.modules.pop(name, None)

    import hypergoal_nltk

    assert get_algorithm("PorterStemmer") is not None
    assert get_algorithm("WordNetLemmatizer") is not None
    assert get_algorithm("PerceptronTagger") is not None
    assert get_algorithm("StopwordRemover") is not None
    assert get_algorithm("FeatureSeqExtractor") is not None
    assert hasattr(hypergoal_nltk, "download")
    assert hasattr(hypergoal_nltk, "status")
    assert hasattr(hypergoal_nltk, "ensure_resources")


def test_hypergoal_nltk_registers_all_generated_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nltk")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry

    clear_registry()
    monkeypatch.setenv("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "0")
    for name in list(sys.modules):
        if name == "hypergoal_nltk" or name.startswith("hypergoal_nltk."):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401
    from hypergoal_nltk._generated import __all__ as generated_all

    missing = [name for name in generated_all if get_algorithm(name) is None]
    assert not missing, f"Generated NLTK wrappers missing in registry: {missing}"


def test_hypergoal_nltk_raises_clear_import_error_without_nltk() -> None:
    code = """
import builtins
import sys

real_import = builtins.__import__

def blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split('.')[0] in {'nltk'}:
        raise ImportError('blocked in test')
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = blocking_import

try:
    import hypergoal_nltk  # noqa: F401
except ImportError as exc:
    message = str(exc)
    if 'hypergoal_nltk requires nltk' not in message:
        raise SystemExit(2)
    sys.exit(0)

raise SystemExit(3)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "HYPERGOAL_NLTK_AUTO_DOWNLOAD": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_hypergoal_nltk_import_is_lazy_about_resources() -> None:
    code = """
import nltk

def always_missing(_path):
    raise LookupError("forced missing")

nltk.data.find = always_missing

import hypergoal_nltk  # noqa: F401
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "HYPERGOAL_NLTK_AUTO_DOWNLOAD": "0"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_hypergoal_nltk_refined_sequence_output_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nltk")

    from hypergoal.core.registry import get_algorithm
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.types import (
        NormalizedDocumentSeq,
        NormalizedTokenSeq,
        Seq,
        Token,
        TokenFeatureSeq,
    )

    clear_registry()
    monkeypatch.setenv("HYPERGOAL_NLTK_AUTO_DOWNLOAD", "0")

    for name in list(sys.modules):
        if name == "hypergoal_nltk" or name.startswith("hypergoal_nltk."):
            sys.modules.pop(name, None)

    import hypergoal_nltk  # noqa: F401

    text_lowerer = get_algorithm("TextLowerer")
    document_lowerer = get_algorithm("DocumentLowerer")
    feature_extractor = get_algorithm("FeatureSeqExtractor")
    space_tokenizer = get_algorithm("SpaceTokenizer")

    assert text_lowerer is not None
    assert document_lowerer is not None
    assert feature_extractor is not None
    assert space_tokenizer is not None

    assert issubclass(text_lowerer.output_type(), NormalizedTokenSeq)
    assert issubclass(document_lowerer.output_type(), NormalizedDocumentSeq)
    assert issubclass(feature_extractor.output_type(), TokenFeatureSeq)
    assert issubclass(space_tokenizer.output_type(), Seq[Token])
