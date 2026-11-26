"""Built-in text-generation metrics."""

from __future__ import annotations

import re
import string
from typing import Iterable, Sequence, cast

from hypergoal.metrics.decorator import metric
from hypergoal.types import GeneratedText, Seq, Target

_ARTICLE_PATTERN = re.compile(r"\b(a|an|the)\b")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_PUNCT_TRANSLATION = str.maketrans("", "", string.punctuation)


def _as_list(values: Sequence[object] | Iterable[object]) -> list[object]:
    return list(values) if not isinstance(values, list) else values


def _normalize_reference_sets(
    y_ref: Sequence[object] | Iterable[object],
) -> list[tuple[str, ...]]:
    normalized: list[tuple[str, ...]] = []
    for item in _as_list(y_ref):
        if isinstance(item, str):
            refs = (item,)
        elif isinstance(item, Sequence):
            refs = tuple(str(value) for value in item if str(value).strip())
        else:
            refs = (str(item),)
        if not refs:
            raise ValueError(
                "Each generation example must have a non-empty reference set."
            )
        normalized.append(refs)
    return normalized


def _normalize_predictions(
    y_pred: Sequence[object] | Iterable[object],
) -> list[str]:
    return [str(item) for item in _as_list(y_pred)]


def _validate_lengths(
    reference_sets: list[tuple[str, ...]], predictions: list[str]
) -> None:
    if not reference_sets:
        raise ValueError("Generation metrics require at least one reference example.")
    if len(reference_sets) != len(predictions):
        raise ValueError(
            "Generation metrics require y_ref and y_pred to have the same length."
        )


def _mean_best_rouge_score(
    reference_sets: list[tuple[str, ...]],
    predictions: list[str],
    *,
    rouge_type: str,
) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=True)
    total = 0.0
    for references, prediction in zip(reference_sets, predictions, strict=True):
        best = max(
            scorer.score(reference, prediction)[rouge_type].fmeasure
            for reference in references
        )
        total += float(best)
    return total / len(predictions)


def _normalize_squad_text(text: str) -> str:
    lower = text.lower()
    without_punct = lower.translate(_PUNCT_TRANSLATION)
    without_articles = _ARTICLE_PATTERN.sub(" ", without_punct)
    return _WHITESPACE_PATTERN.sub(" ", without_articles).strip()


def _squad_tokens(text: str) -> list[str]:
    normalized = _normalize_squad_text(text)
    if not normalized:
        return []
    return normalized.split(" ")


def _squad_exact_match_score(prediction: str, references: tuple[str, ...]) -> float:
    normalized_prediction = _normalize_squad_text(prediction)
    return float(
        any(
            normalized_prediction == _normalize_squad_text(reference)
            for reference in references
        )
    )


def _squad_token_f1_score(prediction: str, references: tuple[str, ...]) -> float:
    prediction_tokens = _squad_tokens(prediction)
    best = 0.0
    for reference in references:
        reference_tokens = _squad_tokens(reference)
        if not prediction_tokens and not reference_tokens:
            best = max(best, 1.0)
            continue
        if not prediction_tokens or not reference_tokens:
            continue
        common = 0
        remaining = list(reference_tokens)
        for token in prediction_tokens:
            if token in remaining:
                common += 1
                remaining.remove(token)
        if common == 0:
            continue
        precision = common / len(prediction_tokens)
        recall = common / len(reference_tokens)
        score = (2.0 * precision * recall) / (precision + recall)
        best = max(best, score)
    return best


@metric(maximize=True)
def rouge1_f1(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)
    return _mean_best_rouge_score(reference_sets, predictions, rouge_type="rouge1")


@metric(maximize=True)
def rouge2_f1(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)
    return _mean_best_rouge_score(reference_sets, predictions, rouge_type="rouge2")


@metric(maximize=True)
def rouge_lsum_f1(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)
    return _mean_best_rouge_score(reference_sets, predictions, rouge_type="rougeLsum")


@metric(maximize=True)
def sacrebleu(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    import sacrebleu as scb

    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)

    max_refs = max(len(reference_set) for reference_set in reference_sets)
    transposed_references: list[list[str]] = []
    for ref_index in range(max_refs):
        column: list[str] = []
        for reference_set in reference_sets:
            if ref_index < len(reference_set):
                column.append(reference_set[ref_index])
            else:
                column.append(reference_set[-1])
        transposed_references.append(column)
    return float(scb.corpus_bleu(predictions, transposed_references).score)


@metric(maximize=True)
def squad_exact_match(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)
    total = 0.0
    for references, prediction in zip(reference_sets, predictions, strict=True):
        total += _squad_exact_match_score(prediction, references)
    return total / len(predictions)


@metric(maximize=True)
def squad_token_f1(
    y_ref: Target[Seq[GeneratedText]],
    y_pred: Seq[GeneratedText],
) -> float:
    reference_sets = _normalize_reference_sets(cast(Sequence[object], y_ref))
    predictions = _normalize_predictions(cast(Sequence[object], y_pred))
    _validate_lengths(reference_sets, predictions)
    total = 0.0
    for references, prediction in zip(reference_sets, predictions, strict=True):
        total += _squad_token_f1_score(prediction, references)
    return total / len(predictions)
