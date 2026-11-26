from __future__ import annotations

from collections.abc import Iterator
import sys

import pytest

from hypergoal.optimization.hyperpriors.llm.schema_validation import (
    load_schema,
    validate_payload_against_schema,
)
from hypergoal.tests.optimization.hyperpriors.prompt_test_data import (
    build_single_chunk_analysis_variables,
)
from hypergoal.optimization.hyperpriors.strategies.single_chunk.surface.action_surface_index import (
    Tier1Budgets,
    build_tier1_action_surface_index_payload,
)

pytest.importorskip("jsonschema")

from hypergoal.core.typesystem import SemanticType

_OUTER_MODEL_SELECTOR = object


class _X(SemanticType):
    pass


class _Y(SemanticType):
    pass


@pytest.fixture()
def isolated_registry() -> Iterator[None]:
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.core.registry.registry import _ALIASES, _REGISTRY

    registry_snapshot = dict(_REGISTRY)
    alias_snapshot = dict(_ALIASES)
    clear_registry()
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(registry_snapshot)
        _ALIASES.clear()
        _ALIASES.update(alias_snapshot)


def test_tier1_action_surface_index_builder_emits_schema_valid_payload() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph

    class A(AlgorithmBase):
        def run(self, x: _X) -> _Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    class B(AlgorithmBase):
        def run(self, x: _X) -> _Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    graph = build_prefix_graph(
        algorithms=[A, B],
        input_types=[_X],
        output_type=_Y,
        include_target=False,
    )

    payload = build_tier1_action_surface_index_payload(
        graph=graph,
        run_id="r1",
        generation=0,
        budgets=Tier1Budgets(),
        max_targets=10,
        created_at_utc="2026-02-23T00:00:00Z",
    )
    assert payload["budgets"]["max_actions"] == 32
    schema = load_schema("action_surface_index.schema.json")
    validate_payload_against_schema(payload=payload, schema=schema)


def test_tier1_action_surface_index_builder_rejects_zero_max_targets() -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph

    class A(AlgorithmBase):
        def run(self, x: _X) -> _Y:
            raise NotImplementedError

        def __init__(self) -> None:
            pass

    graph = build_prefix_graph(
        algorithms=[A],
        input_types=[_X],
        output_type=_Y,
        include_target=False,
    )

    with pytest.raises(ValueError, match="max_targets must be >= 1"):
        _ = build_tier1_action_surface_index_payload(
            graph=graph,
            run_id="r-zero",
            generation=0,
            budgets=Tier1Budgets(),
            max_targets=0,
            created_at_utc="2026-03-01T00:00:00Z",
        )


def test_tier1_action_surface_index_builder_movie_reviews_smoke_renders_prompt_bundle() -> (
    None
):
    pytest.importorskip("sklearn")
    pytest.importorskip("nltk")

    from hypergoal.api import SearchSpace
    from hypergoal.core.grammar import build_prefix_graph
    from hypergoal.core.registry import get_registry
    from hypergoal.core.registry._testing import clear_registry
    from hypergoal.optimization.hyperpriors.prompts import render_prompt_bundle
    from hypergoal.types import Document, Seq, VectorCategorical

    clear_registry()
    for module_name in list(sys.modules):
        if module_name == "hypergoal_sklearn" or module_name.startswith(
            "hypergoal_sklearn."
        ):
            sys.modules.pop(module_name, None)
        if module_name == "hypergoal_nltk" or module_name.startswith("hypergoal_nltk."):
            sys.modules.pop(module_name, None)

    import hypergoal_nltk  # noqa: F401
    import hypergoal_sklearn  # noqa: F401

    search_space = SearchSpace(include_tags=["sklearn", "nltk"])
    algorithms, _meta = search_space.resolve(registry=get_registry())
    assert algorithms

    graph = build_prefix_graph(
        algorithms=algorithms,
        input_types=[Seq[Document]],
        output_type=VectorCategorical,
        include_target=True,
        max_nodes=5_000,
        max_edges=30_000,
    )

    index_payload = build_tier1_action_surface_index_payload(
        graph=graph,
        run_id="mr",
        generation=0,
        budgets=Tier1Budgets(),
        max_targets=16,
        created_at_utc="2026-02-23T00:00:00Z",
    )
    schema = load_schema("action_surface_index.schema.json")
    validate_payload_against_schema(payload=index_payload, schema=schema)

    variables = build_single_chunk_analysis_variables()
    variables.update(
        {
            "generation_number": "0",
            "input_type_names": "Document",
            "output_type_name": "VectorCategorical",
            "dataset_num_rows": "unknown",
            "dataset_description": "Movie reviews polarity classification dataset.",
            "coarse_search_state_text": "- total evaluations: 0",
            "prior_memories_text": "No prior continuity records.",
            "algorithm_local_cards_text": "No algorithm-local cards available.",
            "budgets_encoded": "JSON-v1|kind=budgets\n{}",
            "evidence_encoded": 'JSON-v1|kind=evidence\n{"items":[]}',
            "evidence_pattern_summary": (
                "No repeated bindable evidence patterns were found in this generation."
            ),
        }
    )
    rendered = render_prompt_bundle(
        strategy="single_chunk",
        version="analysis",
        variables=variables,
    )
    # Ensure rendering pipeline itself is healthy; context plumbing is data-only.
    assert "Return exactly one JSON object" in rendered.system_prompt


def test_tier1_action_surface_index_shortlist_prioritizes_categorical_before_boolean_when_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DummyGraph:
        pass

    targets = [
        {
            "chunk_id": "tier1.global",
            "target": "BoolOne",
            "kind": "boolean",
            "bounds": {"p_true_min": 0.0, "p_true_max": 1.0},
        },
        {
            "chunk_id": "tier1.global",
            "target": "CatOne",
            "target_family": "parameter",
            "kind": "categorical",
            "n_options": 3,
            "option_catalog": [
                {"option_idx": 0, "label": "a"},
                {"option_idx": 1, "label": "b"},
                {"option_idx": 2, "label": "c"},
            ],
            "ordering": {
                "catalog_ordering": "cfg.oneof.options_order.v0",
                "notes": "test",
            },
            "bounds": {},
        },
        {
            "chunk_id": "tier1.global",
            "target": "CatTwo",
            "target_family": "parameter",
            "kind": "categorical",
            "n_options": 2,
            "option_catalog": [
                {"option_idx": 0, "label": "x"},
                {"option_idx": 1, "label": "y"},
            ],
            "ordering": {
                "catalog_ordering": "cfg.oneof.options_order.v0",
                "notes": "test",
            },
            "bounds": {},
        },
    ]

    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk."
        "surface.action_surface_index._extract_cfg_targets",
        lambda graph, *, chunk_id: targets,
    )
    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk."
        "surface.action_surface_index._extract_global_algorithm_targets",
        lambda graph, *, chunk_id: [],
    )

    payload = build_tier1_action_surface_index_payload(
        graph=_DummyGraph(),  # type: ignore[arg-type]
        run_id="r1",
        generation=0,
        budgets=Tier1Budgets(),
        max_targets=2,
        created_at_utc="2026-02-28T00:00:00Z",
    )

    shortlisted = payload["targets"]
    assert len(shortlisted) == 2
    assert all(item["kind"] == "categorical" for item in shortlisted)


def test_tier1_action_surface_index_includes_global_algorithm_categorical_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph

    class A(AlgorithmBase):
        def __init__(self) -> None:
            pass

        def run(self, x: _X) -> _Y:
            raise NotImplementedError

    class B(AlgorithmBase):
        def __init__(self) -> None:
            pass

        def run(self, x: _X) -> _Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[A, B],
        input_types=[_X],
        output_type=_Y,
        include_target=False,
    )
    monkeypatch.setattr(
        "hypergoal.optimization.hyperpriors.strategies.single_chunk."
        "surface.action_surface_index._extract_cfg_targets",
        lambda graph, *, chunk_id: [],
    )

    payload = build_tier1_action_surface_index_payload(
        graph=graph,
        run_id="r-struct",
        generation=0,
        budgets=Tier1Budgets(),
        max_targets=32,
        created_at_utc="2026-03-01T00:00:00Z",
    )

    categorical_targets = [
        item for item in payload["targets"] if item["kind"] == "categorical"
    ]

    global_target = next(
        item for item in categorical_targets if item["target"] == "__ALGORITHM_GLOBAL__"
    )
    assert global_target["target_family"] == "algorithm_global"
    option_labels = [opt["label"] for opt in global_target["option_catalog"]]
    assert option_labels == sorted(str(label) for label in option_labels)
    assert set(option_labels) == {"A", "B"}
    assert "__START__" not in option_labels
    assert "__END__" not in option_labels
    assert (
        global_target["ordering"]["catalog_ordering"]
        == "prefix_graph.algorithms.global_weight_plane.v1"
    )
    assert not any(
        item["target_family"] == "algorithm_edge"
        for item in categorical_targets
        if "target_family" in item
    )


def test_tier1_action_surface_index_includes_nested_algorithm_catalog_and_large_selectors(
    isolated_registry,
) -> None:
    from hypergoal.core.algorithms import AlgorithmBase
    from hypergoal.core.grammar import build_prefix_graph
    from hypergoal.core.grammar.cfg import select_algorithm
    from hypergoal.core.registry import register_algorithm

    def _run(self, x: _X) -> _Y:
        raise NotImplementedError

    for index in range(17):
        inner = type(
            f"InnerModel{index:02d}",
            (AlgorithmBase,),
            {
                "__module__": "hypergoal.tests.optimization.hyperpriors.large_selector",
                "run": _run,
            },
        )
        register_algorithm(tags=["inner-model"])(inner)

    globals()["_OUTER_MODEL_SELECTOR"] = select_algorithm(
        _X,
        _Y,
        include_tags=["inner-model"],
    )

    @register_algorithm(tags=["outer-model"])
    class OuterModel(AlgorithmBase):
        def __init__(self, inner: _OUTER_MODEL_SELECTOR) -> None:
            self.inner = inner

        def run(self, x: _X) -> _Y:
            raise NotImplementedError

    graph = build_prefix_graph(
        algorithms=[OuterModel],
        input_types=[_X],
        output_type=_Y,
        include_target=False,
    )

    payload = build_tier1_action_surface_index_payload(
        graph=graph,
        run_id="reachable",
        generation=0,
        budgets=Tier1Budgets(),
        max_targets=64,
        created_at_utc="2026-04-13T00:00:00Z",
    )

    categorical_targets = [
        target for target in payload["targets"] if target["kind"] == "categorical"
    ]
    global_target = next(
        item for item in categorical_targets if item["target"] == "__ALGORITHM_GLOBAL__"
    )
    selector_target = next(
        item for item in categorical_targets if item["target"] == "OuterModel_inner"
    )

    global_labels = {option["label"] for option in global_target["option_catalog"]}
    assert "OuterModel" in global_labels
    assert "InnerModel00" in global_labels
    assert "InnerModel16" in global_labels
    assert selector_target["n_options"] == 17
