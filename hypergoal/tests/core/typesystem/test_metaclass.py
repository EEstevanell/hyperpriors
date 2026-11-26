import pytest


def test_semantic_types_cannot_be_instantiated() -> None:
    from hypergoal.core.typesystem.base import SemanticType, Text

    with pytest.raises(TypeError):
        SemanticType()

    with pytest.raises(TypeError):
        Text()


def test_isinstance_uses_semantic_match() -> None:
    from hypergoal.core.typesystem.base import Text, Word

    assert isinstance("hello", Text)
    assert isinstance("hello", Word)
    assert not isinstance("hello world", Word)


def test_issubclass_uses_semantic_conformance() -> None:
    from hypergoal.core.typesystem.base import (
        Document,
        NormalizedToken,
        Sentence,
        Text,
        Token,
        Word,
    )

    assert issubclass(Word, Sentence)
    assert issubclass(Token, Word)
    assert issubclass(NormalizedToken, Token)
    assert issubclass(Word, Text)
    assert issubclass(Sentence, Text)
    assert issubclass(Document, Text)

    assert not issubclass(Text, Word)
