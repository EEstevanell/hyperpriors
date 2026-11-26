from __future__ import annotations

from hypergoal.types import Chunktag, FeatureSet, Postag, Sentiment, Seq, Stem, Synset


def test_nlp_semantic_types_match_expected_shapes() -> None:
    assert isinstance(("house", "NN"), Postag)
    assert isinstance((("house", "NN"), "B-NP"), Chunktag)
    assert isinstance({"positive": 0.7, "negative": 0.2}, Sentiment)
    assert isinstance({"word": "house", "word+1": "cat"}, FeatureSet)
    assert isinstance("dog.n.01", Synset)
    assert not isinstance("house", Stem)


def test_nlp_seq_types_are_usable() -> None:
    tagged = [("a", "DT"), ("dog", "NN")]
    chunks = [(("a", "DT"), "B-NP"), (("dog", "NN"), "I-NP")]

    assert isinstance(tagged, Seq[Postag])
    assert isinstance(chunks, Seq[Chunktag])


def test_feature_set_rejects_non_string_keys() -> None:
    assert not isinstance({1: "oops"}, FeatureSet)
