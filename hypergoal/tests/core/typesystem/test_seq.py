def test_seq_specialization_is_singleton() -> None:
    from hypergoal.core.typesystem.base import Seq, Word

    assert Seq[Word] is Seq[Word]


def test_seq_subtyping_follows_internal_type() -> None:
    from hypergoal.core.typesystem.base import Seq, Text, Word

    assert issubclass(Seq[Word], Seq)
    assert issubclass(Seq[Word], Seq[Text])
    assert not issubclass(Seq[Text], Seq[Word])


def test_seq_matching_checks_all_elements_and_handles_empty() -> None:
    from hypergoal.core.typesystem.base import Seq, Word

    assert isinstance([], Seq[Word])
    assert isinstance(["hello"], Seq[Word])
    assert not isinstance(["hello world"], Seq[Word])
    assert not isinstance(["hello", "hello world"], Seq[Word])


def test_refined_seq_types_do_not_semantically_match_sibling_or_reverse() -> None:
    from hypergoal.types import (
        Document,
        NormalizedToken,
        NormalizedDocumentSeq,
        NormalizedTokenSeq,
        Seq,
        Token,
        TokenSeq,
        Word,
    )

    assert issubclass(Token, Word)
    assert issubclass(NormalizedToken, Token)
    assert issubclass(TokenSeq, Seq[Word])
    assert issubclass(NormalizedTokenSeq, Seq[Word])
    assert issubclass(NormalizedDocumentSeq, Seq[Document])
    assert not issubclass(Seq[Word], NormalizedTokenSeq)
    assert not issubclass(NormalizedTokenSeq, NormalizedDocumentSeq)
