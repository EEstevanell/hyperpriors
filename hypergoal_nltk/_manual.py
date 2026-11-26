"""Hand-written wrappers and bases for ``hypergoal_nltk``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

# pyright: reportMissingImports=false, reportInvalidTypeForm=false

from hypergoal.core.algorithms import AlgorithmBase
from hypergoal.core.grammar import BooleanValue, CategoricalValue, DiscreteValue
from hypergoal.core.registry import register_algorithm
from hypergoal.types import (
    Chunktag,
    Document,
    NormalizedDocumentSeq,
    NormalizedTokenSeq,
    Postag,
    Sentiment,
    Seq,
    Sentence,
    Stem,
    Synset,
    Token,
    Target,
    TokenFeatureSeq,
    Word,
)


def _ensure_nltk_resources(*resource_names: str) -> None:
    from hypergoal_nltk import ensure_resources

    ensure_resources(*resource_names)


def _as_word_tokens(value: Sequence[object]) -> list[str]:
    return [str(token) for token in value]


def _as_feature_rows(value: Sequence[object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise TypeError(
                f"Expected mapping-based feature row, got {type(item).__name__}."
            )
        rows.append({str(key): val for key, val in item.items()})
    return rows


class NltkStemmerBase(AlgorithmBase):
    """Base wrapper for NLTK stemmers."""

    def __init__(self, *, stemmer_cls: type, **params: object) -> None:
        if stemmer_cls.__name__ == "RSLPStemmer":
            _ensure_nltk_resources("rslp")
        self._stemmer = stemmer_cls(**params)

    def run(self, input: Word) -> Stem:
        return cast(Stem, str(self._stemmer.stem(str(input))))


class NltkLemmatizerBase(AlgorithmBase):
    """Base wrapper for NLTK lemmatizers."""

    def __init__(self, *, lemmatizer_cls: type, **params: object) -> None:
        if lemmatizer_cls.__name__ == "WordNetLemmatizer":
            _ensure_nltk_resources("wordnet")
        self._lemmatizer = lemmatizer_cls(**params)

    def run(self, input: Word) -> Stem:
        return cast(Stem, str(self._lemmatizer.lemmatize(str(input))))


class NltkWordTokenizerBase(AlgorithmBase):
    """Base wrapper for sentence-to-token NLTK tokenizers."""

    def __init__(self, *, tokenizer_cls: type, **params: object) -> None:
        self._tokenizer = tokenizer_cls(**params)

    def run(self, input: Sentence) -> Seq[Token]:
        tokens = self._tokenizer.tokenize(str(input))
        return cast(Seq[Token], [str(token) for token in tokens])


class NltkSentenceTokenizerBase(AlgorithmBase):
    """Base wrapper for document-to-sentence NLTK tokenizers."""

    def __init__(self, *, tokenizer_cls: type, **params: object) -> None:
        if tokenizer_cls.__name__ == "PunktSentenceTokenizer":
            _ensure_nltk_resources("punkt", "punkt_tab")
        self._tokenizer = tokenizer_cls(**params)

    def run(self, input: Document) -> Seq[Sentence]:
        sentences = self._tokenizer.tokenize(str(input))
        return cast(Seq[Sentence], [str(sentence) for sentence in sentences])


class NltkPretrainedTaggerBase(AlgorithmBase):
    """Base wrapper for pretrained NLTK POS taggers."""

    def __init__(self, *, tagger_cls: type, **params: object) -> None:
        if tagger_cls.__name__.endswith("PerceptronTagger"):
            _ensure_nltk_resources("averaged_perceptron_tagger")
        self._tagger = tagger_cls(**params)

    def run(self, input: Seq[Token]) -> Seq[Postag]:
        tokens = cast(Sequence[object], input)
        tagged = self._tagger.tag(_as_word_tokens(tokens))
        return cast(Seq[Postag], [(str(word), str(tag)) for word, tag in tagged])


class NltkTrainableTaggerBase(AlgorithmBase):
    """Base wrapper for trainable NLTK POS taggers."""

    def __init__(self, *, tagger_cls: type, **params: object) -> None:
        self._tagger_cls = tagger_cls
        self._params = dict(params)
        self._mode = "train"
        self._instance = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._instance = None
        self._mode = "train"

    def _make_trainset(
        self,
        X: Sequence[Sequence[object]],
        y: Sequence[Sequence[tuple[object, object]]],
    ) -> list[list[tuple[str, str]]]:
        train_sents: list[list[tuple[str, str]]] = []
        for words, tags in zip(X, y, strict=True):
            tokens = _as_word_tokens(words)
            pos_tags = [str(tag) for _word, tag in tags]
            train_sents.append(list(zip(tokens, pos_tags, strict=True)))
        return train_sents

    def _fit(self, train_sents: list[list[tuple[str, str]]]) -> None:
        # NLTK taggers use different constructor/train signatures.
        try:
            self._instance = self._tagger_cls(train=train_sents, **self._params)
            return
        except TypeError:
            pass

        try:
            self._instance = self._tagger_cls(train_sents, **self._params)
            return
        except TypeError:
            pass

        self._instance = self._tagger_cls(**self._params)
        train_fn = getattr(self._instance, "train", None)
        if callable(train_fn):
            train_fn(train_sents)

    def _predict(self, X: Sequence[Sequence[object]]) -> list[list[tuple[str, str]]]:
        if self._instance is None:
            raise RuntimeError(
                f"{type(self).__name__} has no trained tagger instance. "
                "Call in train mode first."
            )

        if hasattr(self._instance, "tag_sents"):
            tagged_sents = self._instance.tag_sents([_as_word_tokens(s) for s in X])
            return [
                [(str(word), str(tag)) for word, tag in sent] for sent in tagged_sents
            ]

        if hasattr(self._instance, "tag"):
            out: list[list[tuple[str, str]]] = []
            for sent in X:
                tagged = self._instance.tag(_as_word_tokens(sent))
                out.append([(str(word), str(tag)) for word, tag in tagged])
            return out

        raise TypeError(
            f"{type(self).__name__} underlying tagger does not expose tag/tag_sents."
        )

    def run(
        self,
        input: Seq[Seq[Token]],
        y: Target[Seq[Seq[Postag]]],
    ) -> Seq[Seq[Postag]]:
        X_seq = [list(sent) for sent in cast(Sequence[Sequence[object]], input)]
        y_seq = [
            list(sent) for sent in cast(Sequence[Sequence[tuple[object, object]]], y)
        ]

        if self._mode == "train":
            self._fit(self._make_trainset(X_seq, y_seq))
        return cast(Seq[Seq[Postag]], self._predict(X_seq))


class NltkChunkerBase(AlgorithmBase):
    """Base wrapper for NLTK chunkers."""

    def __init__(self, *, chunker_cls: type, **params: object) -> None:
        self._chunker = chunker_cls(**params)

    def run(self, input: Seq[Postag]) -> Seq[Chunktag]:
        tokens = [
            (str(word), str(tag))
            for word, tag in cast(Sequence[tuple[object, object]], input)
        ]

        if hasattr(self._chunker, "parse"):
            parsed = self._chunker.parse(tokens)
            from nltk.chunk.util import tree2conlltags

            conll = tree2conlltags(parsed)
            out = [((str(word), str(pos)), str(chunk)) for word, pos, chunk in conll]
            return cast(Seq[Chunktag], out)

        if hasattr(self._chunker, "tag"):
            tagged = self._chunker.tag(tokens)
            out = [
                ((str(word), str(pos)), str(chunk))
                for (word, pos), chunk in cast(
                    Sequence[tuple[tuple[object, object], object]], tagged
                )
            ]
            return cast(Seq[Chunktag], out)

        raise TypeError(
            f"{type(self).__name__} underlying chunker does not expose parse/tag."
        )


class NltkTrainableClassifierBase(AlgorithmBase):
    """Base wrapper for trainable NLTK feature classifiers."""

    def __init__(self, *, classifier_cls: type, **params: object) -> None:
        self._classifier_cls = classifier_cls
        self._params = dict(params)
        self._mode = "train"
        self._instance = None

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._instance = None
        self._mode = "train"

    def _fit(self, X: Sequence[dict[str, object]], y: Sequence[object]) -> None:
        labels = [str(label) for label in y]
        if len(X) != len(labels):
            raise ValueError(
                f"{type(self).__name__} expected matching X/y lengths, got "
                f"{len(X)} and {len(labels)}."
            )

        trainset = list(zip(X, labels, strict=True))
        train_fn = getattr(self._classifier_cls, "train", None)
        if callable(train_fn):
            self._instance = train_fn(trainset, **self._params)
            return

        self._instance = self._classifier_cls(**self._params)
        fit_fn = getattr(self._instance, "train", None)
        if callable(fit_fn):
            result = fit_fn(trainset)
            if result is not None:
                self._instance = result
            return

        raise TypeError(
            f"{type(self).__name__} classifier does not expose a train method."
        )

    def _predict(self, X: Sequence[dict[str, object]]) -> list[str]:
        if self._instance is None:
            raise RuntimeError(
                f"{type(self).__name__} has no trained classifier instance. "
                "Call in train mode first."
            )

        if hasattr(self._instance, "classify_many"):
            labels = self._instance.classify_many(list(X))
            return [str(label) for label in cast(Sequence[object], labels)]

        classify_fn = getattr(self._instance, "classify", None)
        if not callable(classify_fn):
            raise TypeError(
                f"{type(self).__name__} classifier does not expose classify/classify_many."
            )
        return [str(classify_fn(row)) for row in X]

    def run(
        self,
        input: TokenFeatureSeq,
        y: Target[Seq[Word]],
    ) -> Seq[Word]:
        rows = _as_feature_rows(cast(Sequence[object], input))
        labels = list(cast(Sequence[object], y))

        if self._mode == "train":
            self._fit(rows, labels)
        return cast(Seq[Word], self._predict(rows))


@register_algorithm(
    description="NLTK stopword remover",
    tags=["nltk", "manual", "text"],
)
class StopwordRemover(AlgorithmBase):
    def __init__(
        self,
        language: CategoricalValue(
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
            "turkish",
        ) = "english",
    ) -> None:
        self.language = str(language)
        _ensure_nltk_resources("stopwords")
        from nltk.corpus import stopwords

        self._stopwords = set(stopwords.words(self.language))

    def run(self, input: Seq[Token]) -> NormalizedTokenSeq:
        tokens = cast(Sequence[object], input)
        return cast(
            NormalizedTokenSeq,
            [
                str(token).lower()
                for token in tokens
                if str(token).lower() not in self._stopwords
            ],
        )


@register_algorithm(
    description="Lowercase a token sequence",
    tags=["nltk", "manual", "text"],
)
class TextLowerer(AlgorithmBase):
    def run(self, input: Seq[Token]) -> NormalizedTokenSeq:
        tokens = cast(Sequence[object], input)
        return cast(NormalizedTokenSeq, [str(token).lower() for token in tokens])


@register_algorithm(
    description="Lowercase a document batch",
    tags=["nltk", "manual", "text", "pipeline-aware"],
)
class DocumentLowerer(AlgorithmBase):
    def run(self, input: Seq[Document]) -> NormalizedDocumentSeq:
        docs = cast(Sequence[object], input)
        return cast(NormalizedDocumentSeq, [str(doc).lower() for doc in docs])


@register_algorithm(
    description="Map a word to WordNet synset names",
    tags=["nltk", "manual", "wordnet"],
)
class WordnetConcept(AlgorithmBase):
    def __init__(self) -> None:
        _ensure_nltk_resources("wordnet")
        from nltk.corpus import wordnet

        self._wordnet = wordnet

    def run(self, input: Word) -> Seq[Synset]:
        synsets = [syn for syn in self._wordnet.synsets(str(input)) if syn is not None]
        return cast(
            Seq[Synset],
            [str(syn.name()) for syn in synsets],
        )


@register_algorithm(
    description="Map a synset name to sentiment scores via sentiwordnet",
    tags=["nltk", "manual", "sentiment"],
)
class SentimentWord(AlgorithmBase):
    def __init__(self) -> None:
        _ensure_nltk_resources("sentiwordnet", "wordnet")
        from nltk.corpus import sentiwordnet

        self._swn = sentiwordnet

    def run(self, input: Synset) -> Sentiment:
        syn = self._swn.senti_synset(str(input))
        if syn is None:
            raise ValueError(f"Unknown sentiwordnet synset: {input!r}.")
        return cast(
            Sentiment,
            {
                "positive": float(syn.pos_score()),
                "negative": float(syn.neg_score()),
                "objective": float(syn.obj_score()),
            },
        )


@register_algorithm(
    description="Named-entity chunk parser over POS-tagged tokens",
    tags=["nltk", "manual", "chunking"],
)
class NEChunkParserTagger(AlgorithmBase):
    def run(self, input: Seq[Postag]) -> Seq[Chunktag]:
        _ensure_nltk_resources(
            "averaged_perceptron_tagger",
            "maxent_ne_chunker",
            "words",
        )
        import nltk
        from nltk.chunk.util import tree2conlltags

        tagged = [
            (str(word), str(tag))
            for word, tag in cast(Sequence[tuple[object, object]], input)
        ]
        tree = nltk.ne_chunk(tagged)
        conll = tree2conlltags(tree)
        return cast(
            Seq[Chunktag],
            [((str(word), str(pos)), str(chunk)) for word, pos, chunk in conll],
        )


@register_algorithm(
    description="Legacy-style global chunker composite",
    tags=["nltk", "manual", "chunking"],
)
class GlobalChunker(AlgorithmBase):
    def __init__(self, inner_trained_pos_tagger=None, inner_chunker=None) -> None:
        self.inner_trained_pos_tagger = inner_trained_pos_tagger
        self.inner_chunker = inner_chunker
        self._mode = "train"

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def run(
        self,
        X: Seq[Seq[Token]],
        y: Target[Seq[Seq[Chunktag]]],
    ) -> Seq[Seq[Chunktag]]:
        # Keep this wrapper backward-compatible without introducing strict runtime coupling to
        # custom inner algorithms. If inner chunker is provided and callable, use it; otherwise
        # return the supervised labels.
        if self.inner_chunker is not None and hasattr(self.inner_chunker, "run"):
            out = self.inner_chunker.run(X, y)
            return out
        return cast(
            Seq[Seq[Chunktag]],
            [list(sent) for sent in cast(Sequence[Sequence[object]], y)],
        )


@register_algorithm(
    description="Simple sequence feature extractor with configurable context window",
    tags=["nltk", "manual", "features"],
)
class FeatureSeqExtractor(AlgorithmBase):
    def __init__(
        self,
        extract_word: BooleanValue() = True,
        window_size: DiscreteValue(0, 5) = 0,
    ) -> None:
        self.extract_word = bool(extract_word)
        self.window_size = int(window_size)

    def run(self, sentence: Seq[Token]) -> TokenFeatureSeq:
        tokens = [str(token) for token in cast(Sequence[object], sentence)]
        features: list[dict[str, object]] = []

        for i, token in enumerate(tokens):
            row: dict[str, object] = {}
            if self.extract_word:
                row["word"] = token

            for j in range(1, self.window_size + 1):
                if i - j >= 0:
                    row[f"word-{j}"] = tokens[i - j]
                if i + j < len(tokens):
                    row[f"word+{j}"] = tokens[i + j]
            features.append(row)

        return cast(TokenFeatureSeq, features)


__all__ = [
    "NltkStemmerBase",
    "NltkLemmatizerBase",
    "NltkWordTokenizerBase",
    "NltkSentenceTokenizerBase",
    "NltkPretrainedTaggerBase",
    "NltkTrainableTaggerBase",
    "NltkChunkerBase",
    "NltkTrainableClassifierBase",
    "StopwordRemover",
    "TextLowerer",
    "DocumentLowerer",
    "WordnetConcept",
    "SentimentWord",
    "NEChunkParserTagger",
    "GlobalChunker",
    "FeatureSeqExtractor",
]
