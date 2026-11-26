def test_target_specialization_is_singleton() -> None:
    from hypergoal.core.typesystem.base import Target, Text

    assert Target[Text] is Target[Text]


def test_target_subtyping_does_not_leak_to_inner_type() -> None:
    from hypergoal.core.typesystem.base import Target, Text, Word

    assert issubclass(Target[Word], Target[Text])
    assert not issubclass(Target[Word], Word)
    assert not issubclass(Word, Target[Word])


def test_supervised_is_target_alias() -> None:
    from hypergoal.core.typesystem.base import Supervised, Target, Text

    assert Supervised is Target
    assert Supervised[Text] is Target[Text]


def test_target_does_not_structurally_match_values() -> None:
    from hypergoal.core.typesystem.base import Target, Text

    assert not isinstance("hello", Target[Text])
