from __future__ import annotations

from hypergoal.observability.search_runtime.parser import parse_command


def test_parse_command_supports_required_grammar() -> None:
    assert parse_command("help").ok is True
    assert parse_command("stop").ok is True
    assert parse_command("pipelines on").metadata["enabled"] is True
    assert parse_command("top off").metadata["enabled"] is False
    assert parse_command("errors on").metadata["enabled"] is True
    assert parse_command("graph on").metadata["enabled"] is True
    assert parse_command("model generation current").kind == "model_generation_select"
    assert parse_command("model generation 3").metadata["generation"] == 3
    assert parse_command("explorer base").kind == "explorer_base"
    assert parse_command("explorer effective").kind == "explorer_effective"
    assert parse_command("explorer list").kind == "explorer_list"
    assert parse_command("explorer list limit=15").metadata["limit"] == 15
    assert parse_command("explorer show generation=current").kind == "explorer_show"
    assert (
        parse_command(
            "explorer targets generation=current method=boolean min_abs=0.1 limit=10"
        ).kind
        == "explorer_contexts"
    )
    assert parse_command("explorer target target=Algorithm_optimizer").kind == (
        "explorer_target"
    )
    trace = parse_command("explorer trace target=TGT from=1 to=3 limit=12")
    assert trace.kind == "explorer_trace"
    assert trace.metadata["target"] == "TGT"
    diff = parse_command("explorer diff from=1 to=2 limit=8")
    assert diff.kind == "explorer_diff"
    assert diff.metadata["gen_a"] == 1
    assert diff.metadata["gen_b"] == 2
    graph = parse_command(
        "explorer graph generation=current mode=overlay metric=empirical top_k=5 min_p=0.1 svg=off"
    )
    assert graph.kind == "explorer_graph"
    assert graph.metadata["generation"] == "current"
    assert graph.metadata["graph_mode"] == "overlay"
    assert graph.metadata["metric"] == "empirical"
    assert graph.metadata["top_k"] == 5
    assert graph.metadata["min_p"] == 0.1
    assert graph.metadata["svg_enabled"] is False
    assert parse_command("explorer select 2").kind == "explorer_select"
    assert parse_command("explorer open 2").kind == "explorer_open"
    assert parse_command("explorer detail on").kind == "explorer_detail_toggle"
    assert parse_command("explorer back").kind == "explorer_back"

    inspect_seq = parse_command("inspect seq:12")
    assert inspect_seq.ok is True
    assert inspect_seq.metadata == {"selector_type": "seq", "selector_value": 12}

    inspect_hash = parse_command("inspect abc123")
    assert inspect_hash.ok is True
    assert inspect_hash.metadata == {
        "selector_type": "hash",
        "selector_value": "abc123",
    }

    inspect_clear = parse_command("inspect clear")
    assert inspect_clear.ok is True
    assert inspect_clear.kind == "inspect_clear"


def test_parse_command_rejects_invalid_inputs() -> None:
    assert parse_command(" ").ok is False
    assert parse_command("unknown").ok is False
    assert parse_command("inspect").ok is False
    assert parse_command("model maybe").ok is False
    assert parse_command("model list").ok is False
    assert parse_command("explorer base generation=current").ok is False
    assert parse_command("explorer effective limit=5").ok is False
    assert parse_command("explorer diff from=current to=3").ok is False
    assert parse_command("explorer trace").ok is False
    assert parse_command("explorer target generation=current").ok is False
    assert parse_command("explorer target target=foo generation=current").ok is False
    assert parse_command("explorer target target=foo generation=latest").ok is False
    assert parse_command("explorer open 0").ok is False
    assert parse_command("explorer detail maybe").ok is False
    assert parse_command("explorer graph generation=current mode=unknown").ok is False
    assert parse_command("explorer graph generation=current metric=unknown").ok is False
    assert parse_command("explorer graph generation=current min_p=1.2").ok is False
    assert parse_command("top").ok is False
