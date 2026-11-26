from __future__ import annotations

import pytest

_EXAMPLES_PATH_FRAGMENT = "/hypergoal/tests/examples/"
_HEAVY_EXAMPLE_NODEIDS: tuple[str, ...] = (
    "hypergoal/tests/examples/test_imdb_search_sklearn_nltk.py::"
    "test_imdb_example_emits_raw_probability_artifacts_for_two_generations",
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-examples",
        action="store_true",
        default=False,
        help="Run example/integration tests under hypergoal/tests/examples.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    run_examples = bool(config.getoption("--run-examples"))
    deselected: list[pytest.Item] = []
    selected: list[pytest.Item] = []

    for item in items:
        normalized_item_path = str(item.path).replace("\\", "/")
        is_example = _EXAMPLES_PATH_FRAGMENT in normalized_item_path

        if is_example:
            item.add_marker(pytest.mark.example)
            if not run_examples:
                deselected.append(item)
                continue

        if any(item.nodeid.endswith(nodeid) for nodeid in _HEAVY_EXAMPLE_NODEIDS):
            item.add_marker(pytest.mark.slow)

        selected.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
