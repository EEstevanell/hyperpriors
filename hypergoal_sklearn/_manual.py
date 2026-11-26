"""Hand-written wrappers for `hypergoal_sklearn`.

Generated wrappers remain the default surface; manual wrappers here are reserved
for composite behaviors that cannot be discovered directly from sklearn classes.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import cast

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import BooleanValue, select_algorithm
from hypergoal.core.registry import register_algorithm
from hypergoal.types import (
    Document,
    MatrixContinuousDense,
    NormalizedToken,
    Sentence,
    Seq,
    Stem,
    Token,
    Word,
)

if TYPE_CHECKING:
    from hypergoal.optimization.search.result import JsonValue


@register_algorithm(
    description=(
        "Generic text vectorizer with dynamic NLTK preprocessing "
        "(tokenizer -> optional normalizer -> optional stopword remover). "
        "Delegates vectorization to a discovered sklearn vectorizer wrapper."
    ),
    tags=["sklearn", "manual", "vectorizer", "text", "pipeline-aware", "nltk"],
)
class NltkPreprocessedVectorizer(AlgorithmBase):
    def __init__(
        self,
        *,
        inner_tokenizer: select_algorithm(Sentence, Seq[Token], include=["nltk"]),
        inner_normalizer: select_algorithm(
            Word,
            Stem,
            include=["nltk"],
            active_when="use_normalizer",
        ),
        inner_stopwords: select_algorithm(
            Seq[Token],
            Seq[NormalizedToken],
            include=["stopword"],
            active_when="remove_stopwords",
        ),
        inner_vectorizer: select_algorithm(
            Seq[Document],
            MatrixContinuousDense,
            include=["vectorizer"],
            exceptions=["nltkpreprocessedvectorizer"],
        ),
        lowercase: BooleanValue() = True,
        use_normalizer: BooleanValue() = True,
        remove_stopwords: BooleanValue() = False,
    ) -> None:
        self.inner_tokenizer = inner_tokenizer
        self.inner_normalizer = inner_normalizer
        self.inner_stopwords = inner_stopwords
        self.inner_vectorizer = inner_vectorizer
        self.lowercase = bool(lowercase)
        self.use_normalizer = bool(use_normalizer)
        self.remove_stopwords = bool(remove_stopwords)
        self._mode = "train"

    def _send_mode(self, mode: str) -> None:
        for algorithm in (
            self.inner_tokenizer,
            self.inner_normalizer,
            self.inner_stopwords,
            self.inner_vectorizer,
        ):
            mode_fn = getattr(algorithm, mode, None)
            if callable(mode_fn):
                mode_fn()

    def train(self) -> None:
        self._mode = "train"
        self._send_mode("train")

    def eval(self) -> None:
        self._mode = "eval"
        self._send_mode("eval")

    def reset(self) -> None:
        for algorithm in (
            self.inner_tokenizer,
            self.inner_normalizer,
            self.inner_stopwords,
            self.inner_vectorizer,
        ):
            reset_fn = getattr(algorithm, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._mode = "train"
        self._send_mode("train")

    def _preprocess_document(self, document: str) -> str:
        text = document.lower() if self.lowercase else document

        token_output = self.inner_tokenizer.run(cast(Sentence, text))
        tokens = [str(token) for token in cast(Sequence[object], token_output)]

        if self.use_normalizer:
            tokens = [
                str(self.inner_normalizer.run(cast(Word, token))) for token in tokens
            ]

        if self.remove_stopwords:
            filtered = self.inner_stopwords.run(cast(Seq[Token], tokens))
            tokens = [str(token) for token in cast(Sequence[object], filtered)]

        return " ".join(token for token in tokens if token)

    def run(self, X: Seq[Document]) -> MatrixContinuousDense:
        docs = [
            self._preprocess_document(str(doc)) for doc in cast(Sequence[object], X)
        ]

        # Keep inner vectorizer mode synchronized even if callers only invoke `run`.
        if self._mode == "train":
            train_fn = getattr(self.inner_vectorizer, "train", None)
            if callable(train_fn):
                train_fn()
        else:
            eval_fn = getattr(self.inner_vectorizer, "eval", None)
            if callable(eval_fn):
                eval_fn()

        output = self.inner_vectorizer.run(cast(Seq[Document], docs))
        return cast(MatrixContinuousDense, output)


def ngram_range_from_label(label: str) -> tuple[int, int]:
    _MAP = {"unigram": (1, 1), "bigram": (1, 2), "trigram": (1, 3)}
    if label not in _MAP:
        raise ValueError(f"Unknown ngram_range label: {label!r}")
    return _MAP[label]


def normalize_ngram_range_replay_params(
    *,
    params: Mapping[str, "JsonValue"],
    field: str,
    algorithm_fqcn: str,
) -> tuple[dict[str, "JsonValue"], list[dict[str, "JsonValue"]]]:
    """Normalize exact legacy vectorizer ngram ranges into constructor labels."""

    normalized = dict(params)
    actions: list[dict[str, JsonValue]] = []

    value = normalized.get("ngram_range")
    if isinstance(value, list):
        if len(value) != 2 or any(
            isinstance(item, bool) or not isinstance(item, int) for item in value
        ):
            raise ValueError(
                f"Unsupported legacy ngram_range for {algorithm_fqcn} at "
                f"{field}['ngram_range']: {value!r}. Expected one of [1, 1], [1, 2], or [1, 3]."
            )
        label = {
            (1, 1): "unigram",
            (1, 2): "bigram",
            (1, 3): "trigram",
        }.get((int(value[0]), int(value[1])))
        if label is None:
            raise ValueError(
                f"Unsupported legacy ngram_range for {algorithm_fqcn} at "
                f"{field}['ngram_range']: {value!r}. Expected one of [1, 1], [1, 2], or [1, 3]."
            )
        normalized["ngram_range"] = label
        actions.append(
            {
                "kind": "legacy_vectorizer_ngram_range_list",
                "parameter": "ngram_range",
                "original": list(value),
                "normalized": label,
            }
        )

    return normalized, actions


__all__ = [
    "NltkPreprocessedVectorizer",
    "ngram_range_from_label",
    "normalize_ngram_range_replay_params",
]
