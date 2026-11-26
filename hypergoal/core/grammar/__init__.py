"""Grammar-related search-space builders.

Contents:
- linear prefix-graph substrate for pipeline *structure*,
- AutoGOAL-style CFG generation for algorithm *hyperparameters* (`generate_cfg`),
- uniform sampler for validating the prefix-graph substrate.
"""

from hypergoal.core.grammar.cfg import (
    AlgorithmSelection,
    BooleanValue,
    CategoricalValue,
    ContextFreeGrammar,
    ContinuousValue,
    DiscreteValue,
    Symbol,
    Union,
    select_algorithm,
    selector_gates,
    generate_cfg,
)
from hypergoal.core.grammar.prefix_graph import (
    PrefixGraph,
    PrefixNode,
    build_prefix_graph,
    sample_uniform_pipeline,
)

__all__ = [
    "BooleanValue",
    "AlgorithmSelection",
    "CategoricalValue",
    "ContextFreeGrammar",
    "ContinuousValue",
    "DiscreteValue",
    "PrefixGraph",
    "PrefixNode",
    "Symbol",
    "Union",
    "select_algorithm",
    "selector_gates",
    "build_prefix_graph",
    "generate_cfg",
    "sample_uniform_pipeline",
]
