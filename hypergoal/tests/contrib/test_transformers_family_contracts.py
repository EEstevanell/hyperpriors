from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

pytest.importorskip(
    "hypergoal_transformers",
    reason="hypergoal_transformers is an optional contrib requiring torch + transformers.",
    exc_type=ImportError,
)

from hypergoal_transformers.catalog.manifest import sorted_specs

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = (
    REPO_ROOT / "hypergoal_transformers" / "catalog" / "data" / "models_manifest.json"
)
TRAIN_DATASET_SIZE_DIVISOR_ANNOTATION = "CategoricalValue(1, 2, 4, 8, 16, 32, 64, 128)"
REQUIRED_MANIFEST_VISIBLE_MODELS = {
    "bert-base-uncased",
    "bert-base-cased",
    "distilbert-base-uncased",
    "roberta-base",
    "microsoft/deberta-v3-base",
    "xlm-roberta-base",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "intfloat/e5-base-v2",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-m3",
    "Alibaba-NLP/gte-modernbert-base",
    "bert-base-multilingual-cased",
    "bert-base-multilingual-uncased",
    "gpt2",
    "gpt2-medium",
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B",
    "meta-llama/Llama-3.2-3B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "google/gemma-2-2b-it",
    "google/gemma-2-9b-it",
    "microsoft/Phi-4-mini-instruct",
    "google-t5/t5-small",
    "google-t5/t5-base",
    "google/flan-t5-small",
    "google/flan-t5-base",
    "google/flan-t5-large",
    "facebook/bart-base",
    "facebook/bart-large",
}


def _manifest_rows() -> list[dict[str, object]]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _constructor_param_annotation_and_default(
    *,
    source_path: Path,
    class_name: str,
    param_name: str,
) -> tuple[str, str]:
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in module.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        init = next(
            (
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            ),
            None,
        )
        if init is None:
            raise AssertionError(f"{class_name} is missing __init__")

        for arg, default in zip(init.args.kwonlyargs, init.args.kw_defaults):
            if arg.arg != param_name:
                continue
            if arg.annotation is None:
                raise AssertionError(f"{class_name}.{param_name} is unannotated")
            if default is None:
                raise AssertionError(f"{class_name}.{param_name} is missing a default")
            return ast.unparse(arg.annotation), ast.unparse(default)
    raise AssertionError(f"{class_name}.{param_name} not found in {source_path}")


def test_required_active_family_models_remain_manifest_visible() -> None:
    rows = _manifest_rows()
    model_ids = {
        row["model_id"] for row in rows if isinstance(row.get("model_id"), str)
    }

    missing = sorted(REQUIRED_MANIFEST_VISIBLE_MODELS - model_ids)
    assert not missing, f"Manifest is missing required models: {missing}"


def test_generated_wrapper_sources_carry_family_and_compatibility_tags() -> None:
    embedding_source = (
        REPO_ROOT / "hypergoal_transformers" / "catalog" / "generated" / "embedding.py"
    ).read_text(encoding="utf-8")
    generation_source = (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_generation.py"
    ).read_text(encoding="utf-8")
    conditional_source = (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_generation_conditional.py"
    ).read_text(encoding="utf-8")
    aggregate_source = (
        REPO_ROOT / "hypergoal_transformers" / "catalog" / "generated" / "aggregate.py"
    ).read_text(encoding="utf-8")

    assert '"encoder-embedding"' in embedding_source
    assert '"decoder-generation"' in generation_source
    assert '"encoder-decoder-generation"' in conditional_source
    assert "size_bucket =" not in embedding_source
    assert "size_bucket =" not in generation_source
    assert ".text_classification" not in aggregate_source
    assert ".token_classification" not in aggregate_source
    assert not (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_classification.py"
    ).exists()
    assert not (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "token_classification.py"
    ).exists()


def test_generated_wrapper_sources_expose_resource_metadata_attributes() -> None:
    embedding_source = (
        REPO_ROOT / "hypergoal_transformers" / "catalog" / "generated" / "embedding.py"
    ).read_text(encoding="utf-8")
    generation_source = (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_generation.py"
    ).read_text(encoding="utf-8")

    assert "parameter_count =" in embedding_source
    assert "size_bucket =" not in embedding_source
    assert 'wrapper_origin = "generated"' in embedding_source
    assert "context_window =" in embedding_source
    assert "resource_modes_supported =" in generation_source


def test_generated_base_model_sources_use_concrete_integer_options() -> None:
    generated_dir = REPO_ROOT / "hypergoal_transformers" / "catalog" / "generated"
    sources = [
        (generated_dir / "embedding.py").read_text(encoding="utf-8"),
        (generated_dir / "text_generation.py").read_text(encoding="utf-8"),
        (generated_dir / "text_generation_conditional.py").read_text(encoding="utf-8"),
    ]
    combined = "\n".join(sources)

    assert 'CategoricalValue("xs", "s", "m", "l", "xl")' not in combined
    assert '"12.5%"' not in combined
    assert '"75%"' not in combined
    assert "parameter_count = None" not in combined
    assert "train_batch_size_level: CategoricalValue(4, 8, 16, 32) = 8" in combined
    assert "train_batch_size_level: CategoricalValue(2, 4, 8, 16, 32) = 8" in combined
    assert "self.train_batch_size_level = int(train_batch_size_level)" in combined
    assert "self.input_length_level = int(input_length_level)" in combined


def test_manifest_generation_derives_model_size_specific_microbatch_tables(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    rows = []
    for model_id, parameter_count in (
        ("local/small", 250_000_000),
        ("local/medium", 1_500_000_000),
        ("local/large", 8_000_000_000),
        ("local/xlarge", 8_000_000_001),
    ):
        rows.append(
            {
                "model_id": model_id,
                "status_by_task": {"embedding": "ok"},
                "metadata": {
                    "parameter_count": parameter_count,
                    "context_window": 512,
                },
            }
        )
    manifest_path.write_text(json.dumps(rows), encoding="utf-8")

    specs = {
        spec.model_name: spec
        for spec in sorted_specs(
            manifest_path=manifest_path,
            tasks={"embedding"},
            include_heavy=True,
        )
    }

    train_specs = {
        model_name: next(
            param for param in spec.params if param.name == "train_batch_size_level"
        )
        for model_name, spec in specs.items()
    }
    # Encoder (embedding) tables drop train batches below 4.
    assert train_specs["local/small"].annotation == "CategoricalValue(4, 8, 16, 32)"
    assert train_specs["local/small"].default == "8"
    assert train_specs["local/medium"].annotation == "CategoricalValue(4, 8, 16)"
    assert train_specs["local/medium"].default == "4"
    assert train_specs["local/large"].annotation == "CategoricalValue(4, 8)"
    assert train_specs["local/large"].default == "4"
    assert train_specs["local/xlarge"].annotation == "CategoricalValue(4)"
    assert train_specs["local/xlarge"].default == "4"


def test_manifest_generation_excludes_incomplete_finetune_base_metadata(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    rows = [
        {
            "model_id": "local/missing-count",
            "status_by_task": {"embedding": "ok"},
            "metadata": {"parameter_count": None, "context_window": 512},
        },
        {
            "model_id": "local/missing-context",
            "status_by_task": {"text-generation": "ok"},
            "metadata": {"parameter_count": 50_000_000, "context_window": None},
        },
        {
            "model_id": "local/inference-still-valid",
            "status_by_task": {"text-classification": "ok"},
            "metadata": {"parameter_count": None, "context_window": None},
        },
    ]
    manifest_path.write_text(json.dumps(rows), encoding="utf-8")

    specs = sorted_specs(manifest_path=manifest_path, include_heavy=True)

    assert {spec.model_name for spec in specs} == {"local/inference-still-valid"}


def test_manifest_generation_derives_context_specific_token_tables(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    rows = [
        {
            "model_id": "local/encoder",
            "status_by_task": {"embedding": "ok"},
            "metadata": {"parameter_count": 50_000_000, "context_window": 512},
        },
        {
            "model_id": "local/decoder",
            "status_by_task": {"text-generation": "ok"},
            "metadata": {"parameter_count": 50_000_000, "context_window": 512},
        },
    ]
    manifest_path.write_text(json.dumps(rows), encoding="utf-8")

    specs = {
        spec.model_name: spec
        for spec in sorted_specs(manifest_path=manifest_path, include_heavy=True)
    }
    encoder_input = next(
        param
        for param in specs["local/encoder"].params
        if param.name == "input_length_level"
    )
    decoder_input = next(
        param
        for param in specs["local/decoder"].params
        if param.name == "input_length_level"
    )
    decoder_output = next(
        param
        for param in specs["local/decoder"].params
        if param.name == "output_length_level"
    )

    assert encoder_input.annotation == "CategoricalValue(64, 128, 256, 384, 512)"
    assert encoder_input.default == "256"
    assert decoder_input.annotation == "CategoricalValue(64, 128, 256, 384)"
    assert decoder_input.default == "256"
    assert decoder_output.annotation == "CategoricalValue(16, 32, 64, 128)"
    assert decoder_output.default == "64"


def test_requested_models_generate_wrappers_when_manifest_marks_them_ok() -> None:
    rows = _manifest_rows()
    generation_source = (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_generation.py"
    ).read_text(encoding="utf-8")
    conditional_source = (
        REPO_ROOT
        / "hypergoal_transformers"
        / "catalog"
        / "generated"
        / "text_generation_conditional.py"
    ).read_text(encoding="utf-8")

    generation_targets = {
        "Qwen/Qwen2.5-3B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "google/gemma-2-2b-it",
        "google/gemma-2-9b-it",
        "meta-llama/Llama-3.2-3B-Instruct",
    }
    conditional_targets = {"google/flan-t5-small"}

    for row in rows:
        model_id = row.get("model_id")
        status_by_task = row.get("status_by_task")
        if not isinstance(model_id, str) or not isinstance(status_by_task, dict):
            continue

        if (
            model_id in generation_targets
            and status_by_task.get("text-generation") == "ok"
        ):
            assert model_id in generation_source

        if (
            model_id in conditional_targets
            and status_by_task.get("text-generation-conditional") == "ok"
        ):
            assert model_id in conditional_source


def test_manifest_rows_include_resource_metadata_fields() -> None:
    rows = _manifest_rows()
    assert rows, "Expected committed transformers manifest rows."

    first = rows[0]
    metadata = first.get("metadata")
    assert isinstance(metadata, dict)
    assert "parameter_count" in metadata
    assert "size_bucket" not in metadata
    assert "context_window" in metadata


def test_ok_manifest_rows_have_parameter_counts() -> None:
    rows = _manifest_rows()
    missing = [
        row["model_id"]
        for row in rows
        if isinstance(row.get("model_id"), str)
        and row["model_id"] in REQUIRED_MANIFEST_VISIBLE_MODELS
        and any(status == "ok" for status in row.get("status_by_task", {}).values())
        and row.get("metadata", {}).get("parameter_count") is None
    ]

    assert (
        not missing
    ), f"Expected parameter counts for required ok family models, missing: {missing}"


def test_generative_finetune_wrappers_expose_train_dataset_size_divisor() -> None:
    finetune_dir = REPO_ROOT / "hypergoal_transformers" / "finetune"
    wrapper_specs = [
        (finetune_dir / "causal_lm.py", "HFTextGeneratorFineTuneFull"),
        (finetune_dir / "causal_lm.py", "HFTextGeneratorFineTunePartial"),
        (finetune_dir / "causal_lm.py", "HFTextGeneratorFineTuneLoRA"),
        (finetune_dir / "seq2seq.py", "HFTextGeneratorConditionalFineTuneFull"),
        (finetune_dir / "seq2seq.py", "HFTextGeneratorConditionalFineTunePartial"),
        (finetune_dir / "seq2seq.py", "HFTextGeneratorConditionalFineTuneLoRA"),
    ]

    for source_path, class_name in wrapper_specs:
        annotation, default = _constructor_param_annotation_and_default(
            source_path=source_path,
            class_name=class_name,
            param_name="train_dataset_size_divisor",
        )

        assert annotation == "TRAIN_DATASET_SIZE_DIVISOR"
        assert default == "1"

    for source_name in ("causal_lm.py", "seq2seq.py"):
        source = (finetune_dir / source_name).read_text(encoding="utf-8")
        assert TRAIN_DATASET_SIZE_DIVISOR_ANNOTATION in source
