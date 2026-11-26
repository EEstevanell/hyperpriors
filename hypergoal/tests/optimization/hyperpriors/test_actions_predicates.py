from __future__ import annotations

import pytest

from hypergoal.optimization.hyperpriors.actions.predicates import (
    DecisionRecord,
    decision_trace_from_sampler_decisions,
    PredicateLimits,
    evaluate_predicate,
    parse_predicate_ast,
)


def test_predicate_and_or_evaluates_against_trace_and_pipeline_json() -> None:
    ast = parse_predicate_ast(
        {
            "op": "and",
            "args": [
                {
                    "op": "choice_in",
                    "target": "STRUCT.NEXT|__START__",
                    "option_idx": [1],
                },
                {
                    "op": "or",
                    "args": [
                        {
                            "op": "pipeline_has_algorithm",
                            "algorithm_fqcn": "pkg.AlgA",
                        },
                        {
                            "op": "value_lt",
                            "target": "Dummy_n",
                            "value": 0.0,
                        },
                    ],
                },
            ],
        }
    )
    trace = (
        DecisionRecord(
            method="categorical",
            target="STRUCT.NEXT|__START__",
            value=1,
            n_options=2,
        ),
        DecisionRecord(
            method="discrete",
            target="Dummy_n",
            value=5,
        ),
    )
    pipeline_json = {"algorithms": [{"module": "pkg", "name": "AlgA", "params": {}}]}
    assert (
        evaluate_predicate(ast, decision_trace=trace, pipeline_json=pipeline_json)
        is True
    )


def test_predicate_limits_reject_depth_and_nodes() -> None:
    limits = PredicateLimits(max_ast_depth=2, max_ast_nodes=4, max_args_per_node=16)
    with pytest.raises(Exception, match="max_ast_depth"):
        parse_predicate_ast(
            {
                "op": "and",
                "args": [
                    {
                        "op": "or",
                        "args": [
                            {
                                "op": "and",
                                "args": [
                                    {
                                        "op": "pipeline_has_algorithm",
                                        "algorithm_fqcn": "x.y",
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            limits=limits,
        )


def test_decision_trace_from_sampler_decisions_preserves_target_identity() -> None:
    from hypergoal.optimization.sampling.model import ProbabilityModel
    from hypergoal.optimization.sampling.model_sampler import ModelSampler

    model = ProbabilityModel()
    sampler = ModelSampler(model, random_state=0)

    # Targets may contain '|', so the trace must preserve them exactly (no parsing/splitting).
    handle = "STRUCT.NEXT|__START__"
    _ = sampler._categorical_index(2, handle=handle)
    trace = decision_trace_from_sampler_decisions(sampler.decisions)
    assert trace
    assert trace[-1].target == handle

    limits2 = PredicateLimits(max_ast_nodes=3, max_ast_depth=6, max_args_per_node=16)
    with pytest.raises(Exception, match="max_ast_nodes"):
        parse_predicate_ast(
            {
                "op": "and",
                "args": [
                    {"op": "pipeline_has_algorithm", "algorithm_fqcn": "a.b"},
                    {"op": "pipeline_has_algorithm", "algorithm_fqcn": "c.d"},
                    {"op": "pipeline_has_algorithm", "algorithm_fqcn": "e.f"},
                ],
            },
            limits=limits2,
        )
