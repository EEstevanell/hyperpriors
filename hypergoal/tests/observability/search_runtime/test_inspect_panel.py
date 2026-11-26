from __future__ import annotations

from textual.widgets import Tree

from hypergoal.observability.renderers.base import RunViewState
from hypergoal.observability.renderers.interactive.widgets.inspect_panel import (
    build_inspect_tree,
)
from hypergoal.observability.search_runtime.state_models import PipelineTerminalResult


def test_build_inspect_tree_renders_algorithm_steps_nested_algorithms_and_results() -> (
    None
):
    state = RunViewState(
        run_id="run",
        mode="interactive",
        inspect_selector="seq:1",
        inspect_focus_seq=1,
        inspect_focus_hash="hash-1",
        sampled_pipeline_json_by_hash={
            "hash-1": {
                "algorithms": [
                    {
                        "name": "Vectorizer",
                        "module": "pkg.vec",
                        "params": {
                            "min_df": 2,
                            "inner_vectorizer": {
                                "algorithm": "hypergoal_sklearn._generated.HashingVectorizer",
                                "params": {"binary": True},
                            },
                        },
                    },
                    {
                        "name": "Classifier",
                        "module": "pkg.cls",
                        "params": {"alpha": 0.01},
                    },
                ]
            }
        },
        terminal_result_by_seq={
            1: PipelineTerminalResult(
                evaluation_seq=1,
                status="SUCCESS",
                objectives={"acc": 0.91},
                observations={"inference_time_ms": 12.5},
            )
        },
    )
    tree: Tree[str] = Tree("init")

    build_inspect_tree(tree, state)

    assert "Inspect: seq:1" in str(tree.root.label)
    assert [str(node.label) for node in tree.root.children] == ["Pipeline", "Result"]

    pipeline_node = tree.root.children[0]
    assert len(pipeline_node.children) == 2
    first_step = pipeline_node.children[0]
    assert "Vectorizer" in str(first_step.label)

    nested_labels = [str(child.label) for child in first_step.children]
    assert "min_df=2" in nested_labels
    assert any(
        "inner_vectorizer: HashingVectorizer (sklearn)" == x for x in nested_labels
    )

    result_node = tree.root.children[1]
    result_labels = [str(child.label) for child in result_node.children]
    assert "status=SUCCESS" in result_labels
    assert "objectives" in result_labels
    assert "observations" in result_labels


def test_build_inspect_tree_falls_back_to_repr_when_json_missing() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        inspect_selector="hash:abc",
        inspect_focus_hash="abc123",
        sampled_repr_by_hash={"abc123": "A() -> B()"},
    )
    tree: Tree[str] = Tree("init")

    build_inspect_tree(tree, state)

    assert [str(node.label) for node in tree.root.children] == ["Pipeline", "Result"]
    pipeline_labels = [str(node.label) for node in tree.root.children[0].children]
    assert "repr: A() -> B()" in pipeline_labels
    assert "Structured algorithm parameters unavailable." in pipeline_labels


def test_build_inspect_tree_hides_sklearn_prefix_in_display_name() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        inspect_selector="seq:1",
        inspect_focus_seq=1,
        inspect_focus_hash="hash-1",
        sampled_pipeline_json_by_hash={
            "hash-1": {
                "algorithms": [
                    {
                        "name": "SklearnRandomForestClassifier",
                        "module": "hypergoal_sklearn._generated",
                        "params": {"n_estimators": 100},
                    }
                ]
            }
        },
    )
    tree: Tree[str] = Tree("init")

    build_inspect_tree(tree, state)

    pipeline_node = tree.root.children[0]
    assert len(pipeline_node.children) == 1
    step = pipeline_node.children[0]
    assert str(step.label) == "01. RandomForestClassifier (sklearn)"


def test_build_inspect_tree_renders_crash_details_collapsed() -> None:
    state = RunViewState(
        run_id="run",
        mode="interactive",
        inspect_selector="seq:5",
        inspect_focus_seq=5,
        inspect_focus_hash="hash-5",
        sampled_pipeline_json_by_hash={
            "hash-5": {
                "algorithms": [
                    {
                        "name": "Classifier",
                        "module": "pkg.cls",
                        "params": {"alpha": 0.2},
                    }
                ]
            }
        },
        terminal_result_by_seq={
            5: PipelineTerminalResult(
                evaluation_seq=5,
                status="CRASH",
                objectives={},
                observations={"partial_time_ms": 100.0},
                error_type="CRASH",
                error_message="Process crashed (exitcode=-9).",
                error_traceback="Traceback line 1\nTraceback line 2",
                warnings=("worker warning",),
                crash_exit_code=-9,
                crash_signal="SIGKILL",
                custom={"epsilon_greed": False},
            )
        },
    )
    tree: Tree[str] = Tree("init")

    build_inspect_tree(tree, state)

    result_node = tree.root.children[1]
    child_labels = [str(child.label) for child in result_node.children]
    assert "status=CRASH" in child_labels
    assert "summary" in child_labels
    assert "Crash details" in child_labels

    crash_node = next(
        child for child in result_node.children if str(child.label) == "Crash details"
    )
    assert crash_node.is_expanded is False
    crash_labels = _collect_labels(crash_node)
    assert "error_traceback" in crash_labels
    assert "Traceback line 1" in crash_labels
    assert "Traceback line 2" in crash_labels


def _collect_labels(node) -> list[str]:  # noqa: ANN001
    labels = [str(node.label)]
    for child in node.children:
        labels.extend(_collect_labels(child))
    return labels
