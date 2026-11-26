from __future__ import annotations

import pytest

from hypergoal.metrics import MetricResolver


def test_generation_metrics_resolve_via_registry() -> None:
    from hypergoal.metrics import (
        rouge1_f1,
        rouge2_f1,
        rouge_lsum_f1,
        sacrebleu,
        squad_exact_match,
        squad_token_f1,
    )
    from hypergoal.types import GeneratedText, Seq, Target

    expected_names = {
        "rouge1_f1": rouge1_f1,
        "rouge2_f1": rouge2_f1,
        "rouge_lsum_f1": rouge_lsum_f1,
        "sacrebleu": sacrebleu,
        "squad_exact_match": squad_exact_match,
        "squad_token_f1": squad_token_f1,
    }

    resolver = MetricResolver()
    for name, fn in expected_names.items():
        spec = resolver.resolve(name)
        assert spec.name == name
        assert spec.signature["y_ref"] is Target[Seq[GeneratedText]]
        assert spec.signature["y_pred"] is Seq[GeneratedText]
        assert resolver.resolve(fn).name == name


def test_rouge_metrics_score_exact_match_as_one() -> None:
    from hypergoal.metrics.generation import rouge1_f1, rouge2_f1, rouge_lsum_f1

    refs = ["The cat sat on the mat."]
    preds = ["The cat sat on the mat."]

    assert rouge1_f1(refs, preds) == pytest.approx(1.0)
    assert rouge2_f1(refs, preds) == pytest.approx(1.0)
    assert rouge_lsum_f1(refs, preds) == pytest.approx(1.0)


def test_sacrebleu_accepts_multi_reference_examples() -> None:
    from hypergoal.metrics.generation import sacrebleu

    refs = [
        ("The cat sat on the mat.", "A cat sat on the mat."),
        ("The dog barked loudly.", "A dog barked loudly."),
    ]
    preds = [
        "A cat sat on the mat.",
        "The dog barked loudly.",
    ]

    assert sacrebleu(refs, preds) == pytest.approx(100.0)


def test_squad_exact_match_uses_standard_normalization() -> None:
    from hypergoal.metrics.generation import squad_exact_match

    refs = [("The Eiffel Tower",)]
    preds = ["the eiffel tower!!!"]

    assert squad_exact_match(refs, preds) == pytest.approx(1.0)


def test_squad_token_f1_scores_partial_overlap() -> None:
    from hypergoal.metrics.generation import squad_token_f1

    refs = [("big red apple",)]
    preds = ["big apple"]

    assert squad_token_f1(refs, preds) == pytest.approx(0.8)


def test_generation_metrics_reject_empty_reference_sets() -> None:
    from hypergoal.metrics.generation import rouge1_f1, sacrebleu, squad_exact_match

    refs = [()]
    preds = ["prediction"]

    with pytest.raises(ValueError, match="reference set"):
        rouge1_f1(refs, preds)
    with pytest.raises(ValueError, match="reference set"):
        sacrebleu(refs, preds)
    with pytest.raises(ValueError, match="reference set"):
        squad_exact_match(refs, preds)
