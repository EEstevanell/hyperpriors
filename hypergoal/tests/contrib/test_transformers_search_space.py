from __future__ import annotations

from collections import deque
import inspect
import sys

import pytest

from hypergoal.core.grammar import build_prefix_graph
from hypergoal.core.grammar.prefix_graph import Node, PrefixGraph
from hypergoal.core.registry import get_registry
from hypergoal.core.registry._testing import clear_registry
from hypergoal.core.typesystem import Target
from hypergoal.core.grammar.cfg import generate_cfg
from hypergoal.optimization.sampling.model import ProbabilityModel
from hypergoal.optimization.sampling.model_sampler import ModelSampler
from hypergoal.optimization.sampling.prefix_graph import (
    sample_pipeline_from_prefix_graph,
)
from hypergoal.optimization.sampling.sampler import Sampler
from hypergoal.types import (
    GeneratedText,
    MatrixContinuousDense,
    Prompt,
    Seq,
    Sentence,
    VectorCategorical,
)


def _purge_transformers_modules() -> None:
    for name in list(sys.modules):
        if name == "hypergoal_transformers" or name.startswith(
            "hypergoal_transformers."
        ):
            sys.modules.pop(name, None)


def _load_transformers_wrappers(*, task: str) -> list[type]:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    clear_registry()
    _purge_transformers_modules()

    import hypergoal_transformers  # noqa: F401
    from hypergoal_transformers import list_wrappers

    wrappers = list_wrappers(tasks={task}, include_heavy=False)
    assert wrappers, f"Expected some transformers wrappers for task={task!r}."
    return wrappers


def _has_start_to_end_path(graph: PrefixGraph) -> bool:
    seen: set[Node] = set()
    q: deque[Node] = deque([graph.start])
    while q:
        n = q.popleft()
        if n in seen:
            continue
        seen.add(n)
        if n == graph.end:
            return True
        q.extend(graph.successors(n))
    return False


@pytest.mark.parametrize(
    ("task", "input_types", "output_type", "empty_root_values"),
    [
        (
            "embedding",
            [Seq[Sentence]],
            MatrixContinuousDense,
            {Seq[Sentence]: []},
        ),
        (
            "text-generation",
            [Seq[Prompt]],
            Seq[GeneratedText],
            {Seq[Prompt]: []},
        ),
        (
            "text-generation-conditional",
            [Seq[Prompt]],
            Seq[GeneratedText],
            {Seq[Prompt]: []},
        ),
    ],
)
def test_transformers_prefix_graph_and_sampling_are_valid_and_offline_safe(
    task: str,
    input_types: list[type],
    output_type: type,
    empty_root_values: dict[type, object],
) -> None:
    wrappers = _load_transformers_wrappers(task=task)

    graph = build_prefix_graph(
        algorithms=wrappers,
        input_types=input_types,
        output_type=output_type,
        include_target=True,
    )

    assert graph.successors(graph.start)
    assert graph.predecessors(graph.end)
    assert _has_start_to_end_path(graph)

    sampler = ModelSampler(
        ProbabilityModel(),
        random_state=7,
    )
    pipeline, _trace = sample_pipeline_from_prefix_graph(
        graph,
        sampler,
        registry=wrappers,
        max_iterations=100,
    )

    # Must be executable without downloading/loading HF weights. Wrappers are required
    # to short-circuit on empty inputs.
    values = pipeline.run(root_values=empty_root_values)
    assert output_type in values

    out = values[output_type]
    if task == "embedding":
        assert getattr(out, "shape", None) is not None
        assert out.shape[0] == 0
    else:
        assert len(out) == 0


@pytest.mark.parametrize(
    "task",
    [
        "embedding",
        "text-generation",
        "text-generation-conditional",
    ],
)
def test_transformers_wrapper_cfg_sampling_produces_metadata_only_selectors(
    task: str,
) -> None:
    wrappers = _load_transformers_wrappers(task=task)
    wrapper_cls = wrappers[0]

    grammar = generate_cfg(wrapper_cls, registry=wrappers)
    obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=50)

    assert isinstance(obj, wrapper_cls)
    assert obj.wrapper_origin == "generated"
    assert isinstance(obj.model_name, str) and obj.model_name
    assert "train_batch_size_level" in inspect.signature(wrapper_cls).parameters
    assert "input_length_level" in inspect.signature(wrapper_cls).parameters
    if task == "embedding":
        assert "output_length_level" not in inspect.signature(wrapper_cls).parameters
        assert not hasattr(obj, "output_length_level")
    else:
        assert "output_length_level" in inspect.signature(wrapper_cls).parameters
        assert hasattr(obj, "output_length_level")
    assert hasattr(obj, "train_batch_size_level")
    assert hasattr(obj, "input_length_level")
    assert not hasattr(obj, "batch_size")
    assert not hasattr(obj, "max_length")
    assert not hasattr(obj, "max_new_tokens")
    assert not hasattr(obj, "temperature")
    assert not hasattr(obj, "truncation")
    assert not hasattr(obj, "do_sample")

    # Defensive sanity: type system roots include Target[T] in supervised tasks; it must
    # remain distinct from prediction type.
    assert not issubclass(Target[VectorCategorical], VectorCategorical)


def test_encoder_classifier_cfg_uses_nested_embedding_selector_and_hides_seed() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    clear_registry()
    _purge_transformers_modules()

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

    registry = [entry.cls for entry in get_registry().values()]
    grammar = generate_cfg(HFTextClassifierFineTuneFull, registry=registry)
    productions = grammar.productions_by_name()

    assert "HFTextClassifierFineTuneFull_seed" not in productions
    assert "HFTextClassifierFineTuneFull_mixed_precision" not in productions
    assert "HFTextClassifierFineTuneFull_quantization" not in productions
    assert "HFTextClassifierFineTuneFull_resource_mode" in productions
    assert "HFTextClassifierFineTuneFull_base_model" in productions
    assert not any(
        name.startswith("HFTextClassifierFineTuneFull_base_model_")
        for name in productions
    )

    obj = grammar.sample(sampler=Sampler(random_state=0), max_iterations=100)

    assert isinstance(obj, HFTextClassifierFineTuneFull)
    base_model_entry = get_registry()[obj.base_model.__class__.__name__]
    assert "classification-base-model" in base_model_entry.tags
    assert "encoder-embedding" in base_model_entry.tags
    assert hasattr(obj.base_model, "train_batch_size_level")
    assert hasattr(obj.base_model, "input_length_level")
    assert not hasattr(obj, "train_batch_size")
    assert not hasattr(obj, "predict_batch_size")
    assert not hasattr(obj, "input_max_length")
    assert hasattr(obj, "optimizer")
    assert hasattr(obj, "lr_scheduler")
    assert hasattr(obj, "warmup_ratio")
    assert hasattr(obj, "gradient_accumulation_steps")
    assert hasattr(obj, "resource_mode")
    assert (
        "train_batch_size_level"
        in inspect.signature(obj.base_model.__class__).parameters
    )
    assert (
        "input_length_level" in inspect.signature(obj.base_model.__class__).parameters
    )
    assert (
        "train_batch_size"
        not in inspect.signature(HFTextClassifierFineTuneFull).parameters
    )
    assert (
        "predict_batch_size"
        not in inspect.signature(HFTextClassifierFineTuneFull).parameters
    )
    assert (
        "input_max_length"
        not in inspect.signature(HFTextClassifierFineTuneFull).parameters
    )


def test_generation_finetune_cfg_uses_nested_generated_model_selectors() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    clear_registry()
    _purge_transformers_modules()

    import hypergoal_transformers

    hypergoal_transformers.register_finetune_wrappers()
    from hypergoal_transformers.finetune.seq2seq import (
        HFTextGeneratorConditionalFineTuneFull,
    )
    from hypergoal_transformers.finetune.causal_lm import (
        HFTextGeneratorFineTuneFull,
    )

    registry = [entry.cls for entry in get_registry().values()]

    decoder_grammar = generate_cfg(HFTextGeneratorFineTuneFull, registry=registry)
    decoder = decoder_grammar.sample(
        sampler=Sampler(random_state=0), max_iterations=100
    )
    assert isinstance(decoder, HFTextGeneratorFineTuneFull)
    decoder_base_entry = get_registry()[decoder.base_model.__class__.__name__]
    assert "generation-base-model" in decoder_base_entry.tags
    assert "causal-lm-base-model" in decoder_base_entry.tags
    assert "encoder-decoder-generation" not in decoder_base_entry.tags
    assert hasattr(decoder.base_model, "train_batch_size_level")
    assert hasattr(decoder.base_model, "input_length_level")
    assert hasattr(decoder.base_model, "output_length_level")
    assert not hasattr(decoder, "train_batch_size")
    assert not hasattr(decoder, "predict_batch_size")
    assert not hasattr(decoder, "generation_max_new_tokens")
    assert hasattr(decoder, "generation_temperature")
    assert hasattr(decoder, "generation_do_sample")
    assert not any(
        name.startswith("HFTextGeneratorFineTuneFull_base_model_")
        for name in decoder_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorFineTuneFull_seed" not in decoder_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorFineTuneFull_mixed_precision"
        not in decoder_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorFineTuneFull_quantization"
        not in decoder_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorFineTuneFull_resource_mode"
        in decoder_grammar.productions_by_name()
    )

    seq2seq_grammar = generate_cfg(
        HFTextGeneratorConditionalFineTuneFull,
        registry=registry,
    )
    seq2seq = seq2seq_grammar.sample(
        sampler=Sampler(random_state=1),
        max_iterations=100,
    )
    assert isinstance(seq2seq, HFTextGeneratorConditionalFineTuneFull)
    seq2seq_base_entry = get_registry()[seq2seq.base_model.__class__.__name__]
    assert "generation-base-model" in seq2seq_base_entry.tags
    assert "seq2seq-base-model" in seq2seq_base_entry.tags
    assert "encoder-decoder-generation" in seq2seq_base_entry.tags
    assert not any(
        name.startswith("HFTextGeneratorConditionalFineTuneFull_base_model_")
        for name in seq2seq_grammar.productions_by_name()
    )
    assert hasattr(seq2seq.base_model, "train_batch_size_level")
    assert hasattr(seq2seq.base_model, "input_length_level")
    assert hasattr(seq2seq.base_model, "output_length_level")
    assert not hasattr(seq2seq, "train_batch_size")
    assert not hasattr(seq2seq, "predict_batch_size")
    assert not hasattr(seq2seq, "target_max_length")
    assert hasattr(seq2seq, "optimizer")
    assert hasattr(seq2seq, "lr_scheduler")
    assert (
        "HFTextGeneratorConditionalFineTuneFull_mixed_precision"
        not in seq2seq_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorConditionalFineTuneFull_quantization"
        not in seq2seq_grammar.productions_by_name()
    )
    assert (
        "HFTextGeneratorConditionalFineTuneFull_resource_mode"
        in seq2seq_grammar.productions_by_name()
    )
    assert (
        "train_batch_size"
        not in inspect.signature(HFTextGeneratorFineTuneFull).parameters
    )
    assert (
        "predict_batch_size"
        not in inspect.signature(HFTextGeneratorFineTuneFull).parameters
    )
    assert (
        "input_max_length"
        not in inspect.signature(HFTextGeneratorFineTuneFull).parameters
    )
    assert (
        "generation_max_new_tokens"
        not in inspect.signature(HFTextGeneratorFineTuneFull).parameters
    )
    assert (
        "train_batch_size"
        not in inspect.signature(HFTextGeneratorConditionalFineTuneFull).parameters
    )
    assert (
        "predict_batch_size"
        not in inspect.signature(HFTextGeneratorConditionalFineTuneFull).parameters
    )
    assert (
        "target_max_length"
        not in inspect.signature(HFTextGeneratorConditionalFineTuneFull).parameters
    )
