"""Generation specs for ``hypergoal_nltk`` wrappers."""

from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass
import io
import math
import numbers
from typing import Iterable, Literal, Protocol, Sequence, cast
import importlib
import inspect
import pkgutil
import re
import warnings

RunKind = Literal[
    "stemmer",
    "lemmatizer",
    "tokenizer_word",
    "tokenizer_sentence",
    "pretrained_tagger",
    "trainable_tagger",
    "chunker",
    "classifier",
]


@dataclass(frozen=True, slots=True)
class ParamSpec:
    name: str
    annotation: str
    default: str
    convert_with: str | None = None


@dataclass(frozen=True, slots=True)
class WrapperSpec:
    class_name: str
    nltk_module: str
    nltk_class: str
    run_kind: RunKind
    description: str
    tags: tuple[str, ...]
    params: tuple[ParamSpec, ...] = ()


def _validate_wrapper_class_name(class_name: str) -> None:
    if class_name.startswith(("Sklearn", "Nltk")):
        raise ValueError(
            f"Generated wrapper class '{class_name}' uses a synthetic prefix."
        )
    if class_name.endswith("Stateful"):
        raise ValueError(
            f"Generated wrapper class '{class_name}' uses a synthetic suffix."
        )


_MAX_DISCOVERED_PARAMS_PER_WRAPPER = 6
_MAX_CATEGORICAL_OPTIONS_PER_PARAM = 8

DEFAULT_DISCOVERY_EXCLUDED_PARAMETER_NAMES: frozenset[str] = frozenset(
    {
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
        "Trained",
        "verbose",
        "load",
    }
)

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
_DOC_NUMERIC_RANGE_PATTERN = re.compile(
    r"(?i)(?:range|between)\s*[\[\(]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
)
_DOC_MIN_BOUND_PATTERN = re.compile(
    r"(?i)(?:>=|greater than or equal to|at least)\s*(-?\d+(?:\.\d+)?)"
)
_DOC_MAX_BOUND_PATTERN = re.compile(
    r"(?i)(?:<=|less than or equal to|at most)\s*(-?\d+(?:\.\d+)?)"
)


_LANGUAGE_OPTIONS = (
    "arabic",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "hungarian",
    "italian",
    "norwegian",
    "portuguese",
    "romanian",
    "russian",
    "spanish",
    "swedish",
)

_LANGUAGE_ANNOTATION = (
    "CategoricalValue(" + ", ".join(repr(v) for v in _LANGUAGE_OPTIONS) + ")"
)


def _is_valid_categorical_string_option(value: str) -> bool:
    lowered = value.lower()
    if lowered in _DOC_OPTION_SKIP_VALUES:
        return False
    if not value:
        return False
    if len(value) > 60:
        return False
    if any(char in value for char in ("\r", "\n", "\t")):
        return False
    return True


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
        return repr(float(float_value))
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


def _validate_param_spec(*, wrapper_class_name: str, param: ParamSpec) -> None:
    if not param.annotation.startswith("CategoricalValue("):
        return

    options = _parse_categorical_annotation(param.annotation)
    if options is None:
        raise ValueError(
            f"{wrapper_class_name}.{param.name}: invalid categorical annotation "
            f"{param.annotation!r}"
        )
    if len(options) < 2:
        raise ValueError(
            f"{wrapper_class_name}.{param.name}: categorical option set must include "
            "at least two options."
        )

    for option in options:
        if isinstance(option, str) and not _is_valid_categorical_string_option(option):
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
        _validate_wrapper_class_name(spec.class_name)
        for param in spec.params:
            _validate_param_spec(wrapper_class_name=spec.class_name, param=param)


class _Stemmer(Protocol):
    def stem(self, value: str) -> object: ...


class _Lemmatizer(Protocol):
    def lemmatize(self, value: str) -> object: ...


class _Tokenizer(Protocol):
    def tokenize(self, value: str) -> object: ...


class _Tagger(Protocol):
    def tag(self, tokens: Sequence[str]) -> object: ...


CURATED_WRAPPERS: tuple[WrapperSpec, ...] = (
    WrapperSpec(
        class_name="Cistem",
        nltk_module="nltk.stem.cistem",
        nltk_class="Cistem",
        run_kind="stemmer",
        description="NLTK Cistem stemmer",
        tags=("nltk", "stemmer"),
        params=(
            ParamSpec(
                name="case_insensitive",
                annotation="BooleanValue()",
                default="False",
                convert_with="bool",
            ),
        ),
    ),
    WrapperSpec(
        class_name="ISRIStemmer",
        nltk_module="nltk.stem.isri",
        nltk_class="ISRIStemmer",
        run_kind="stemmer",
        description="NLTK ISRI stemmer",
        tags=("nltk", "stemmer"),
    ),
    WrapperSpec(
        class_name="LancasterStemmer",
        nltk_module="nltk.stem.lancaster",
        nltk_class="LancasterStemmer",
        run_kind="stemmer",
        description="NLTK Lancaster stemmer",
        tags=("nltk", "stemmer"),
        params=(
            ParamSpec(
                name="strip_prefix_flag",
                annotation="BooleanValue()",
                default="False",
                convert_with="bool",
            ),
        ),
    ),
    WrapperSpec(
        class_name="PorterStemmer",
        nltk_module="nltk.stem.porter",
        nltk_class="PorterStemmer",
        run_kind="stemmer",
        description="NLTK Porter stemmer",
        tags=("nltk", "stemmer"),
    ),
    WrapperSpec(
        class_name="RSLPStemmer",
        nltk_module="nltk.stem.rslp",
        nltk_class="RSLPStemmer",
        run_kind="stemmer",
        description="NLTK RSLP stemmer",
        tags=("nltk", "stemmer"),
    ),
    WrapperSpec(
        class_name="SnowballStemmer",
        nltk_module="nltk.stem.snowball",
        nltk_class="SnowballStemmer",
        run_kind="stemmer",
        description="NLTK Snowball stemmer",
        tags=("nltk", "stemmer"),
        params=(
            ParamSpec(
                name="language",
                annotation=_LANGUAGE_ANNOTATION,
                default='"english"',
            ),
        ),
    ),
    WrapperSpec(
        class_name="WordNetLemmatizer",
        nltk_module="nltk.stem.wordnet",
        nltk_class="WordNetLemmatizer",
        run_kind="lemmatizer",
        description="NLTK WordNet lemmatizer",
        tags=("nltk", "lemmatizer"),
    ),
    WrapperSpec(
        class_name="PerceptronTagger",
        nltk_module="nltk.tag.perceptron",
        nltk_class="PerceptronTagger",
        run_kind="pretrained_tagger",
        description="NLTK pretrained Perceptron POS tagger",
        tags=("nltk", "tagger", "pretrained"),
    ),
    WrapperSpec(
        class_name="AffixTagger",
        nltk_module="nltk.tag.sequential",
        nltk_class="AffixTagger",
        run_kind="trainable_tagger",
        description="NLTK AffixTagger trainable POS tagger",
        tags=("nltk", "tagger", "trainable"),
        params=(
            ParamSpec(
                name="affix_length",
                annotation="DiscreteValue(-6, 6)",
                default="3",
                convert_with="int",
            ),
            ParamSpec(
                name="min_stem_length",
                annotation="DiscreteValue(1, 8)",
                default="2",
                convert_with="int",
            ),
            ParamSpec(
                name="cutoff",
                annotation="DiscreteValue(0, 10)",
                default="0",
                convert_with="int",
            ),
        ),
    ),
    WrapperSpec(
        class_name="BigramTagger",
        nltk_module="nltk.tag.sequential",
        nltk_class="BigramTagger",
        run_kind="trainable_tagger",
        description="NLTK BigramTagger trainable POS tagger",
        tags=("nltk", "tagger", "trainable"),
        params=(
            ParamSpec(
                name="cutoff",
                annotation="DiscreteValue(0, 10)",
                default="0",
                convert_with="int",
            ),
        ),
    ),
    WrapperSpec(
        class_name="ClassifierBasedPOSTagger",
        nltk_module="nltk.tag.sequential",
        nltk_class="ClassifierBasedPOSTagger",
        run_kind="trainable_tagger",
        description="NLTK ClassifierBasedPOSTagger",
        tags=("nltk", "tagger", "trainable"),
    ),
    WrapperSpec(
        class_name="TrigramTagger",
        nltk_module="nltk.tag.sequential",
        nltk_class="TrigramTagger",
        run_kind="trainable_tagger",
        description="NLTK TrigramTagger trainable POS tagger",
        tags=("nltk", "tagger", "trainable"),
        params=(
            ParamSpec(
                name="cutoff",
                annotation="DiscreteValue(0, 10)",
                default="0",
                convert_with="int",
            ),
        ),
    ),
    WrapperSpec(
        class_name="UnigramTagger",
        nltk_module="nltk.tag.sequential",
        nltk_class="UnigramTagger",
        run_kind="trainable_tagger",
        description="NLTK UnigramTagger trainable POS tagger",
        tags=("nltk", "tagger", "trainable"),
        params=(
            ParamSpec(
                name="cutoff",
                annotation="DiscreteValue(0, 10)",
                default="0",
                convert_with="int",
            ),
        ),
    ),
    WrapperSpec(
        class_name="TnT",
        nltk_module="nltk.tag.tnt",
        nltk_class="TnT",
        run_kind="trainable_tagger",
        description="NLTK TnT trainable POS tagger",
        tags=("nltk", "tagger", "trainable"),
        params=(
            ParamSpec(
                name="N",
                annotation="DiscreteValue(500, 2000)",
                default="1000",
                convert_with="int",
            ),
            ParamSpec(
                name="C",
                annotation="BooleanValue()",
                default="False",
                convert_with="bool",
            ),
        ),
    ),
    WrapperSpec(
        class_name="TweetTokenizer",
        nltk_module="nltk.tokenize.casual",
        nltk_class="TweetTokenizer",
        run_kind="tokenizer_word",
        description="NLTK TweetTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
        params=(
            ParamSpec(
                name="preserve_case",
                annotation="BooleanValue()",
                default="True",
                convert_with="bool",
            ),
            ParamSpec(
                name="reduce_len",
                annotation="BooleanValue()",
                default="False",
                convert_with="bool",
            ),
            ParamSpec(
                name="strip_handles",
                annotation="BooleanValue()",
                default="False",
                convert_with="bool",
            ),
        ),
    ),
    WrapperSpec(
        class_name="MWETokenizer",
        nltk_module="nltk.tokenize.mwe",
        nltk_class="MWETokenizer",
        run_kind="tokenizer_word",
        description="NLTK MWETokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
        params=(
            ParamSpec(
                name="separator",
                annotation='CategoricalValue("_", " ")',
                default='"_"',
            ),
        ),
    ),
    WrapperSpec(
        class_name="PunktSentenceTokenizer",
        nltk_module="nltk.tokenize.punkt",
        nltk_class="PunktSentenceTokenizer",
        run_kind="tokenizer_sentence",
        description="NLTK PunktSentenceTokenizer",
        tags=("nltk", "tokenizer", "sentence-tokenizer"),
    ),
    WrapperSpec(
        class_name="BlanklineTokenizer",
        nltk_module="nltk.tokenize.blankline",
        nltk_class="BlanklineTokenizer",
        run_kind="tokenizer_sentence",
        description="NLTK BlanklineTokenizer",
        tags=("nltk", "tokenizer", "sentence-tokenizer"),
    ),
    WrapperSpec(
        class_name="WhitespaceTokenizer",
        nltk_module="nltk.tokenize.regexp",
        nltk_class="WhitespaceTokenizer",
        run_kind="tokenizer_word",
        description="NLTK WhitespaceTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
    WrapperSpec(
        class_name="WordPunctTokenizer",
        nltk_module="nltk.tokenize.regexp",
        nltk_class="WordPunctTokenizer",
        run_kind="tokenizer_word",
        description="NLTK WordPunctTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
    WrapperSpec(
        class_name="SExprTokenizer",
        nltk_module="nltk.tokenize.sexpr",
        nltk_class="SExprTokenizer",
        run_kind="tokenizer_word",
        description="NLTK SExprTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
        params=(
            ParamSpec(
                name="parens",
                annotation='CategoricalValue("()", "[]", "{}")',
                default='"()"',
            ),
            ParamSpec(
                name="strict",
                annotation="BooleanValue()",
                default="True",
                convert_with="bool",
            ),
        ),
    ),
    WrapperSpec(
        class_name="LineTokenizer",
        nltk_module="nltk.tokenize.simple",
        nltk_class="LineTokenizer",
        run_kind="tokenizer_sentence",
        description="NLTK LineTokenizer",
        tags=("nltk", "tokenizer", "sentence-tokenizer"),
        params=(
            ParamSpec(
                name="blanklines",
                annotation='CategoricalValue("discard", "keep")',
                default='"discard"',
            ),
        ),
    ),
    WrapperSpec(
        class_name="SpaceTokenizer",
        nltk_module="nltk.tokenize.simple",
        nltk_class="SpaceTokenizer",
        run_kind="tokenizer_word",
        description="NLTK SpaceTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
    WrapperSpec(
        class_name="TabTokenizer",
        nltk_module="nltk.tokenize.simple",
        nltk_class="TabTokenizer",
        run_kind="tokenizer_word",
        description="NLTK TabTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
    WrapperSpec(
        class_name="ToktokTokenizer",
        nltk_module="nltk.tokenize.toktok",
        nltk_class="ToktokTokenizer",
        run_kind="tokenizer_word",
        description="NLTK ToktokTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
    WrapperSpec(
        class_name="TreebankWordTokenizer",
        nltk_module="nltk.tokenize.treebank",
        nltk_class="TreebankWordTokenizer",
        run_kind="tokenizer_word",
        description="NLTK TreebankWordTokenizer",
        tags=("nltk", "tokenizer", "word-tokenizer"),
    ),
)


DEFAULT_DISCOVERY_MODULE_PREFIXES: tuple[str, ...] = (
    "nltk.chunk",
    "nltk.stem",
    "nltk.tag",
    "nltk.tokenize",
)

DEFAULT_DISCOVERY_EXCLUDED_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "ClassifierI",
        "MultiClassifierI",
        "ChunkParserI",
        "MaxentFeatureEncodingI",
        "FunctionBackedMaxentFeatureEncoding",
        "BinaryMaxentFeatureEncoding",
        "TypedMaxentFeatureEncoding",
        "TadmEventMaxentFeatureEncoding",
        "GISEncoding",
        "ConditionalExponentialClassifier",
        "MaxentClassifier",
        "TadmMaxentClassifier",
        "RegexpTokenizer",
        "ReppTokenizer",
        "SyllableTokenizer",
        "TextTilingTokenizer",
        "TokenizerI",
        "SequentialBackoffTagger",
        "TaggerI",
        "ContextTagger",
        "NgramTagger",
        "NgramTokenizer",
        "RTEFeatureExtractor",
        "Senna",
        "StanfordNERTagger",
        "StanfordPOSTagger",
        "StanfordTagger",
        "StanfordTokenizer",
        "HunposTagger",
        "SklearnClassifier",
        "WekaClassifier",
        "NEChunkParserTagger",
        "RegexpChunkParser",
        "RegexpParser",
        "NEChunkParser",
    }
)

_DISCOVERY_PARAM_OVERRIDES: dict[str, dict[str, ParamSpec | None]] = {
    "PorterStemmer": {
        "mode": ParamSpec(
            name="mode",
            annotation=(
                'CategoricalValue("NLTK_EXTENSIONS", "MARTIN_EXTENSIONS", '
                '"ORIGINAL_ALGORITHM")'
            ),
            default='"NLTK_EXTENSIONS"',
        )
    }
}


def _fits_module_prefixes(module: str, prefixes: Iterable[str]) -> bool:
    return any(module.startswith(prefix) for prefix in prefixes)


def _iter_nltk_classes(
    *,
    module_prefixes: tuple[str, ...],
    excluded_class_names: frozenset[str],
) -> tuple[tuple[str, str, type], ...]:
    try:
        import nltk
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Discovery mode requires nltk. Install nltk contrib dependencies first."
        ) from exc

    discovered: list[tuple[str, str, type]] = []

    module_infos = sorted(
        pkgutil.walk_packages(nltk.__path__, prefix="nltk."),
        key=lambda info: info.name,
    )

    for module_info in module_infos:
        module_name = module_info.name
        if not _fits_module_prefixes(module_name, module_prefixes):
            continue
        if "._" in module_name:
            continue

        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue

        for class_name, cls in sorted(inspect.getmembers(module, inspect.isclass)):
            if class_name.startswith("_"):
                continue
            if class_name in excluded_class_names:
                continue
            if "stanford" in class_name.lower():
                continue
            if cls.__module__.startswith("typing"):
                continue
            if not _fits_module_prefixes(cls.__module__, module_prefixes):
                continue
            discovered.append((class_name, cls.__module__, cls))

    return tuple(discovered)


def _try_construct_with_value(
    cls: type[object],
    *,
    parameter_name: str,
    value: object,
) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls(**{parameter_name: value})
        return True
    except Exception:
        return False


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
        literal = _literal_source(candidate)
        if literal is None or literal in seen:
            return
        if not _try_construct_with_value(
            cls, parameter_name=parameter_name, value=candidate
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

    if parameter_name == "language":
        for language in _LANGUAGE_OPTIONS:
            _add_option(language)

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


def _parameter_name_is_non_negative(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith(("n_", "max_", "min_", "num_")) or any(
        token in lowered
        for token in ("count", "depth", "iter", "length", "size", "window")
    )


def _parameter_name_is_positive(name: str) -> bool:
    lowered = name.lower()
    return any(
        token in lowered
        for token in ("alpha", "beta", "cutoff", "eps", "epsilon", "gamma", "tol")
    )


def _validated_int_bounds(
    cls: type[object],
    *,
    parameter_name: str,
    default_value: int,
) -> tuple[int, int] | None:
    non_negative = _parameter_name_is_non_negative(parameter_name)
    if default_value > 0:
        low = max(0, default_value // 2) if non_negative else default_value // 2
        high = max(default_value + 1, default_value * 2)
    elif default_value == 0:
        if non_negative:
            low, high = 0, 16
        else:
            low, high = -8, 8
    else:
        low = default_value * 2
        high = max(default_value + 1, default_value // 2)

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
            low, high = 1e-6, 1.0
        elif non_negative:
            low, high = 0.0, 1.0
        else:
            low, high = -1.0, 1.0
    else:
        low = default_value * 10.0
        high = default_value / 10.0

    doc_bounds = _numeric_doc_bounds(cls, parameter_name=parameter_name)
    if doc_bounds is not None:
        if math.isfinite(doc_bounds[0]):
            low = max(low, doc_bounds[0])
        if math.isfinite(doc_bounds[1]):
            high = min(high, doc_bounds[1])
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


def _discover_param_specs_for_nltk_class(cls: type[object]) -> tuple[ParamSpec, ...]:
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
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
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


def _is_token_sequence(value: object) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    seq = cast(Sequence[object], value)
    return all(isinstance(item, str) for item in seq)


def _looks_like_pos_tag_sequence(value: object) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    pairs = cast(Sequence[object], value)
    for item in pairs:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            return False
    return True


def _looks_like_chunk_tag_sequence(value: object) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    triples = cast(Sequence[object], value)
    for item in triples:
        if not isinstance(item, tuple) or len(item) != 2:
            return False
        token_tag, chunk = item
        if (
            not isinstance(token_tag, tuple)
            or len(token_tag) != 2
            or not isinstance(token_tag[0], str)
            or not isinstance(token_tag[1], str)
            or not isinstance(chunk, str)
        ):
            return False
    return True


def _as_chunk_tag_sequence(
    value: object,
) -> Sequence[tuple[tuple[str, str], str]] | None:
    if _looks_like_chunk_tag_sequence(value):
        return cast(Sequence[tuple[tuple[str, str], str]], value)

    try:
        from nltk.chunk.util import tree2conlltags
    except Exception:
        return None

    try:
        conll = tree2conlltags(value)
    except Exception:
        return None
    if not _is_token_sequence([token for token, _pos, _chunk in conll]):
        return None
    converted = [((str(token), str(pos)), str(chunk)) for token, pos, chunk in conll]
    if not _looks_like_chunk_tag_sequence(converted):
        return None
    return converted


def _is_label_sequence(value: object) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    labels = cast(Sequence[object], value)
    return all(isinstance(item, str) for item in labels)


def _probe_stemmer(cls: type) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stemmer = cast(_Stemmer, cls())
            out = stemmer.stem("running")
    except Exception:
        return False
    return isinstance(out, str)


def _probe_lemmatizer(cls: type) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lemmatizer = cast(_Lemmatizer, cls())
            out = lemmatizer.lemmatize("running")
    except Exception:
        return False
    return isinstance(out, str)


def _infer_tokenizer_kind(
    *,
    class_name: str,
    module_name: str,
    sample_output: Sequence[str],
) -> RunKind:
    lowered = f"{module_name}.{class_name}".lower()
    if any(marker in lowered for marker in ("sentence", "punkt", "blankline")):
        return "tokenizer_sentence"
    if sample_output and any(" " in token for token in sample_output):
        return "tokenizer_sentence"
    return "tokenizer_word"


def _probe_tokenizer(
    class_name: str,
    module_name: str,
    cls: type,
) -> RunKind | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tokenizer = cast(_Tokenizer, cls())
    except Exception:
        return None

    if not hasattr(tokenizer, "tokenize"):
        return None

    sample = "First sentence. Second sentence for tokenization."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = tokenizer.tokenize(sample)
    except Exception:
        return None
    if not _is_token_sequence(out):
        return None

    tokens = cast(Sequence[str], out)
    if len(tokens) == 0:
        return None
    return _infer_tokenizer_kind(
        class_name=class_name,
        module_name=module_name,
        sample_output=tokens,
    )


def _probe_pretrained_tagger(cls: type) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tagger = cast(_Tagger, cls())
    except Exception:
        return False

    if not hasattr(tagger, "tag"):
        return False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = tagger.tag(["this", "is", "a", "test"])
    except Exception:
        return False
    return _looks_like_pos_tag_sequence(out)


def _probe_trainable_tagger(cls: type) -> bool:
    tagged = [[("this", "DT"), ("is", "VBZ"), ("a", "DT"), ("test", "NN")]]
    candidate = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            candidate = cls(train=tagged)
    except Exception:
        pass

    if candidate is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                candidate = cls(tagged)
        except Exception:
            pass

    if candidate is None:
        return False

    if not hasattr(candidate, "tag"):
        return False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = cast(_Tagger, candidate).tag(["this", "is", "a", "test"])
    except Exception:
        return False
    return _looks_like_pos_tag_sequence(out)


def _probe_chunker(module_name: str, cls: type) -> bool:
    if not module_name.startswith("nltk.chunk"):
        return False
    sample = [("John", "NNP"), ("works", "VBZ"), ("there", "RB")]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chunker = cls()
    except Exception:
        return False

    if hasattr(chunker, "parse"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = chunker.parse(sample)
            return _as_chunk_tag_sequence(out) is not None
        except Exception:
            pass

    if hasattr(chunker, "tag"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = chunker.tag(sample)
            return _as_chunk_tag_sequence(out) is not None
        except Exception:
            return False
    return False


def _probe_classifier(module_name: str, cls: type) -> bool:
    if not module_name.startswith("nltk.classify"):
        return False
    trainset = [
        ({"word": "good", "contains_g": True}, "pos"),
        ({"word": "bad", "contains_g": False}, "neg"),
        ({"word": "great", "contains_g": True}, "pos"),
    ]
    candidate = None

    train_fn = getattr(cls, "train", None)
    if callable(train_fn):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    candidate = train_fn(trainset)
        except Exception:
            candidate = None

    if candidate is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                candidate = cls()
        except Exception:
            return False

    if hasattr(candidate, "classify_many"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    labels = candidate.classify_many(
                        [features for features, _ in trainset]
                    )
            return _is_label_sequence(labels)
        except Exception:
            return False

    if not hasattr(candidate, "classify"):
        return False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                out = [candidate.classify(features) for features, _label in trainset]
    except Exception:
        return False
    return _is_label_sequence(out)


def discover_wrapper_specs(
    *,
    max_wrappers: int | None = None,
    module_prefixes: tuple[str, ...] = DEFAULT_DISCOVERY_MODULE_PREFIXES,
    excluded_class_names: frozenset[str] = DEFAULT_DISCOVERY_EXCLUDED_CLASS_NAMES,
) -> tuple[WrapperSpec, ...]:
    if max_wrappers is not None and max_wrappers <= 0:
        raise ValueError("max_wrappers must be >= 1 when provided.")

    specs: list[WrapperSpec] = []

    for class_name, module_name, cls in _iter_nltk_classes(
        module_prefixes=module_prefixes,
        excluded_class_names=excluded_class_names,
    ):
        if max_wrappers is not None and len(specs) >= max_wrappers:
            break

        run_kind: RunKind | None = None
        tags: tuple[str, ...] = ()
        description = ""

        if _probe_stemmer(cls):
            run_kind = "stemmer"
            tags = ("nltk", "stemmer")
            description = f"NLTK {class_name} stemmer"
        elif _probe_lemmatizer(cls):
            run_kind = "lemmatizer"
            tags = ("nltk", "lemmatizer")
            description = f"NLTK {class_name} lemmatizer"
        else:
            tokenizer_kind = _probe_tokenizer(class_name, module_name, cls)
            if tokenizer_kind is not None:
                run_kind = tokenizer_kind
                if tokenizer_kind == "tokenizer_sentence":
                    tags = ("nltk", "tokenizer", "sentence-tokenizer")
                    description = f"NLTK {class_name} sentence tokenizer"
                else:
                    tags = ("nltk", "tokenizer", "word-tokenizer")
                    description = f"NLTK {class_name} word tokenizer"
            elif _probe_chunker(module_name, cls):
                run_kind = "chunker"
                tags = ("nltk", "chunker")
                description = f"NLTK {class_name} chunker"
            elif _probe_classifier(module_name, cls):
                run_kind = "classifier"
                tags = ("nltk", "classifier", "trainable")
                description = f"NLTK {class_name} trainable classifier"
            elif _probe_pretrained_tagger(cls):
                run_kind = "pretrained_tagger"
                tags = ("nltk", "tagger", "pretrained")
                description = f"NLTK pretrained {class_name} POS tagger"
            elif _probe_trainable_tagger(cls):
                run_kind = "trainable_tagger"
                tags = ("nltk", "tagger", "trainable")
                description = f"NLTK {class_name} trainable POS tagger"

        if run_kind is None:
            continue

        specs.append(
            WrapperSpec(
                class_name=class_name,
                nltk_module=module_name,
                nltk_class=class_name,
                run_kind=run_kind,
                description=description,
                tags=tags,
                params=_discover_param_specs_for_nltk_class(cls),
            )
        )

    deduped: dict[str, WrapperSpec] = {}
    for spec in specs:
        if spec.class_name not in deduped:
            deduped[spec.class_name] = spec
    return tuple(sorted(deduped.values(), key=lambda spec: spec.class_name))


def sorted_specs(
    *,
    discover: bool = False,
    max_wrappers: int | None = None,
) -> tuple[WrapperSpec, ...]:
    if not discover:
        ordered = tuple(sorted(CURATED_WRAPPERS, key=lambda spec: spec.class_name))
        validate_wrapper_specs(ordered)
        return ordered

    merged: dict[str, WrapperSpec] = {
        spec.class_name: spec
        for spec in discover_wrapper_specs(max_wrappers=max_wrappers)
    }
    # Discovery is canonical; curated specs are fallback-only for classes that
    # cannot be discovered in the current environment/version.
    for spec in CURATED_WRAPPERS:
        merged.setdefault(spec.class_name, spec)
    ordered = tuple(sorted(merged.values(), key=lambda spec: spec.class_name))
    validate_wrapper_specs(ordered)
    return ordered
