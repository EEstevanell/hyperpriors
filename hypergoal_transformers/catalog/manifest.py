"""Manifest-backed generation specs for `hypergoal_transformers` wrappers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Literal

TaskKind = Literal[
    "embedding",
    "text-classification",
    "token-classification",
    "text-generation",
    "text-generation-conditional",
]

ALL_TASKS: tuple[TaskKind, ...] = (
    "embedding",
    "text-classification",
    "token-classification",
    "text-generation",
    "text-generation-conditional",
)

GENERATED_TASKS: tuple[TaskKind, ...] = (
    "embedding",
    "text-generation",
    "text-generation-conditional",
)

BASE_MODEL_TASKS: frozenset[TaskKind] = frozenset(GENERATED_TASKS)
_ENCODER_CONTEXT_FRACTION_NUMERATORS: tuple[int, ...] = (1, 2, 4, 6, 8)
_DECODER_CONTEXT_FRACTION_NUMERATORS: tuple[int, ...] = (1, 2, 4, 6)
_CONTEXT_FRACTION_DENOMINATOR = 8
_OUTPUT_LENGTH_CANDIDATES: tuple[int, ...] = (16, 32, 64, 128, 256)
_MICROBATCH_OPTIONS_BY_BUCKET: tuple[tuple[int, tuple[int, ...], int], ...] = (
    (250_000_000, (2, 4, 8, 16, 32), 8),
    (1_500_000_000, (1, 2, 4, 8, 16), 4),
    (8_000_000_000, (1, 2, 4, 8), 2),
)
_MICROBATCH_XLARGE_OPTIONS: tuple[int, ...] = (1, 2, 4)
_MICROBATCH_XLARGE_DEFAULT = 1
# Encoder (embedding) base models never offer train batches below this size: batches
# of 1-2 made most encoder-classifier evaluations exhaust their time budget.
_ENCODER_MIN_TRAIN_BATCH_SIZE = 4


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """A constructor parameter emitted into a generated wrapper."""

    name: str
    annotation: str
    default: str
    convert_with: str | None = None


@dataclass(frozen=True, slots=True)
class WrapperSpec:
    """A manifest-backed transformers wrapper generation spec."""

    class_name: str
    model_name: str
    run_kind: TaskKind
    description: str
    tags: tuple[str, ...]
    params: tuple[ParamSpec, ...]
    metadata_attrs: tuple[tuple[str, object], ...] = ()


TEXT_CLASSIFIER_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        name="batch_size",
        annotation="DiscreteValue(1, 128)",
        default="8",
        convert_with="int",
    ),
    ParamSpec(
        name="max_length",
        annotation="DiscreteValue(32, 1024)",
        default="256",
        convert_with="int",
    ),
    ParamSpec(
        name="truncation",
        annotation="BooleanValue()",
        default="True",
        convert_with="bool",
    ),
)

TOKEN_CLASSIFIER_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        name="batch_size",
        annotation="DiscreteValue(1, 128)",
        default="8",
        convert_with="int",
    ),
    ParamSpec(
        name="max_length",
        annotation="DiscreteValue(32, 1024)",
        default="256",
        convert_with="int",
    ),
    ParamSpec(
        name="truncation",
        annotation="BooleanValue()",
        default="True",
        convert_with="bool",
    ),
    ParamSpec(
        name="aggregation_strategy",
        annotation='CategoricalValue("none", "simple", "first", "average", "max")',
        default='"simple"',
    ),
)

TEXT_GENERATION_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec(
        name="batch_size",
        annotation="DiscreteValue(1, 64)",
        default="4",
        convert_with="int",
    ),
    ParamSpec(
        name="max_length",
        annotation="DiscreteValue(32, 1024)",
        default="256",
        convert_with="int",
    ),
    ParamSpec(
        name="max_new_tokens",
        annotation="DiscreteValue(8, 1024)",
        default="128",
        convert_with="int",
    ),
    ParamSpec(
        name="temperature",
        annotation="ContinuousValue(0.1, 2.0)",
        default="1.0",
        convert_with="float",
    ),
    ParamSpec(
        name="truncation",
        annotation="BooleanValue()",
        default="True",
        convert_with="bool",
    ),
    ParamSpec(
        name="do_sample",
        annotation="BooleanValue()",
        default="False",
        convert_with="bool",
    ),
)

PARAMS_BY_TASK: dict[TaskKind, tuple[ParamSpec, ...]] = {
    "text-classification": TEXT_CLASSIFIER_PARAMS,
    "token-classification": TOKEN_CLASSIFIER_PARAMS,
}

BASE_CLASS_BY_TASK: dict[TaskKind, str] = {
    "embedding": "TransformersSentenceEmbeddingBase",
    "text-classification": "TransformersTextClassifierBase",
    "token-classification": "TransformersTokenClassifierBase",
    "text-generation": "TransformersTextGenerationBase",
    "text-generation-conditional": "TransformersConditionalGenerationBase",
}

TAG_BY_TASK: dict[TaskKind, str] = {
    "embedding": "embedding",
    "text-classification": "classifier",
    "token-classification": "token-classifier",
    "text-generation": "text-generation",
    "text-generation-conditional": "text-generation-conditional",
}

FAMILY_TAG_BY_TASK: dict[TaskKind, str] = {
    "embedding": "encoder-embedding",
    "text-classification": "compatibility-only",
    "token-classification": "token-classifier",
    "text-generation": "decoder-generation",
    "text-generation-conditional": "encoder-decoder-generation",
}

DESCRIPTION_BY_TASK: dict[TaskKind, str] = {
    "embedding": "HF sentence embedding model",
    "text-classification": "HF text classifier",
    "token-classification": "HF token classifier",
    "text-generation": "HF text generation model",
    "text-generation-conditional": "HF conditional text generation model",
}

RESOURCE_MODES_SUPPORTED_BY_TASK: dict[TaskKind, tuple[str, ...]] = {
    "embedding": ("fp32", "bf16", "fp16"),
    "text-classification": ("fp32", "bf16", "fp16"),
    "token-classification": ("fp32", "bf16", "fp16"),
    "text-generation": ("fp32", "bf16", "fp16", "int8", "int4"),
    "text-generation-conditional": ("fp32", "bf16", "fp16", "int8", "int4"),
}

LEGACY_CLASS_PREFIXES: tuple[str, ...] = (
    "HFEmbedding",
    "HFTextClassifier",
    "HFTokenClassifier",
    "HFTextGeneratorConditional",
    "HFTextGenerator",
)


def package_path(*parts: str) -> Path:
    """Return an absolute path inside `hypergoal_transformers`."""

    return Path(__file__).resolve().parent.joinpath("data", *parts)


def default_curated_path() -> Path:
    return package_path("models_curated.json")


def default_manifest_path() -> Path:
    return package_path("models_manifest.json")


def default_heavy_overrides_path() -> Path:
    return package_path("heavy_overrides.json")


def default_manifest_report_path() -> Path:
    return package_path("models_manifest_report.md")


def default_metadata_overrides_path() -> Path:
    return package_path("models_metadata_overrides.json")


def _normalize_task(value: object) -> TaskKind | None:
    if not isinstance(value, str):
        return None
    if value in ALL_TASKS:
        return value
    return None


def _normalize_task_set(values: object) -> set[TaskKind]:
    if values is None:
        return set()
    if not isinstance(values, list):
        return set()

    result: set[TaskKind] = set()
    for raw in values:
        task = _normalize_task(raw)
        if task is not None:
            result.add(task)
    return result


def load_curated(path: Path | None = None) -> dict[str, object]:
    """Load curated model universe JSON."""

    target = default_curated_path() if path is None else path
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Curated file must contain an object: {target}")
    return payload


def load_manifest(path: Path | None = None) -> list[dict[str, object]]:
    """Load models manifest JSON rows."""

    target = default_manifest_path() if path is None else path
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError(f"Manifest file must contain an array: {target}")

    rows: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _model_slug(model_name: str) -> str:
    chunks = re.findall(r"[A-Za-z0-9]+", model_name)
    slug = "".join(chunk[:1].upper() + chunk[1:] for chunk in chunks)
    if not slug:
        return "UnknownModel"
    if slug[0].isdigit():
        return f"M{slug}"
    return slug


def _class_name_from_model(task: TaskKind, model_name: str) -> str:
    _ = task
    return _model_slug(model_name)


def _class_name_with_collision_suffix(
    *,
    candidate: str,
    task: TaskKind,
    model_name: str,
    used: set[str],
) -> str:
    if candidate not in used:
        return candidate

    digest = hashlib.sha1(f"{task}:{model_name}".encode("utf-8")).hexdigest()[:8]
    patched = f"{candidate}X{digest}"
    if patched in used:
        raise RuntimeError(
            "Hash collision in generated wrapper names for "
            f"task={task!r}, model={model_name!r}"
        )
    return patched


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _base_model_metadata(row: dict[str, object]) -> tuple[object, object]:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    context_window = metadata.get("context_window")
    if context_window is None and metadata.get("model_type") == "t5":
        # T5-family configs often omit an explicit max position field even though
        # the tokenizer/runtime contract is still a 512-token window.
        context_window = 512
    return metadata.get("parameter_count"), context_window


def _model_supports_finetune_base_params(row: dict[str, object]) -> bool:
    parameter_count, context_window = _base_model_metadata(row)
    return _is_positive_int(parameter_count) and _is_positive_int(context_window)


def _categorical_int_annotation(options: tuple[int, ...]) -> str:
    if not options:
        raise ValueError("Generated categorical integer options must not be empty.")
    return f"CategoricalValue({', '.join(str(option) for option in options)})"


def _context_length_options(*, context_window: int, task: TaskKind) -> tuple[int, ...]:
    numerators = (
        _DECODER_CONTEXT_FRACTION_NUMERATORS
        if task == "text-generation"
        else _ENCODER_CONTEXT_FRACTION_NUMERATORS
    )
    values = {
        max(
            1,
            int(context_window) * numerator // _CONTEXT_FRACTION_DENOMINATOR,
        )
        for numerator in numerators
    }
    return tuple(sorted(value for value in values if value <= int(context_window)))


def _output_length_options(
    *,
    context_window: int,
    input_options: tuple[int, ...],
    task: TaskKind,
) -> tuple[int, ...]:
    max_output = int(context_window)
    if task == "text-generation":
        max_output = max(0, int(context_window) - max(input_options))
    return tuple(option for option in _OUTPUT_LENGTH_CANDIDATES if option <= max_output)


def _microbatch_options(
    parameter_count: int, task: TaskKind
) -> tuple[tuple[int, ...], int]:
    options, default = _MICROBATCH_XLARGE_OPTIONS, _MICROBATCH_XLARGE_DEFAULT
    for upper_bound, bucket_options, bucket_default in _MICROBATCH_OPTIONS_BY_BUCKET:
        if int(parameter_count) <= upper_bound:
            options, default = bucket_options, bucket_default
            break
    if task == "embedding":
        options = tuple(
            option for option in options if option >= _ENCODER_MIN_TRAIN_BATCH_SIZE
        )
        default = max(default, options[0])
    return options, default


def _base_model_params(row: dict[str, object], task: TaskKind) -> tuple[ParamSpec, ...]:
    parameter_count, context_window = _base_model_metadata(row)
    if not _is_positive_int(parameter_count) or not _is_positive_int(context_window):
        model_name = row.get("model_id", "<unknown>")
        raise ValueError(
            "Generated fine-tune base-model wrappers require positive integer "
            f"parameter_count and context_window metadata: {model_name!r}."
        )

    train_options, train_default = _microbatch_options(parameter_count, task)
    input_options = _context_length_options(context_window=context_window, task=task)
    if not input_options:
        raise ValueError(
            f"Could not derive input token options for context_window={context_window!r}."
        )

    params = [
        ParamSpec(
            name="train_batch_size_level",
            annotation=_categorical_int_annotation(train_options),
            default=str(train_default),
            convert_with="int",
        ),
        ParamSpec(
            name="input_length_level",
            annotation=_categorical_int_annotation(input_options),
            default=str(input_options[len(input_options) // 2]),
            convert_with="int",
        ),
    ]
    if task in {"text-generation", "text-generation-conditional"}:
        output_options = _output_length_options(
            context_window=context_window,
            input_options=input_options,
            task=task,
        )
        if not output_options:
            raise ValueError(
                "Could not derive output token options for "
                f"context_window={context_window!r}, task={task!r}."
            )
        params.append(
            ParamSpec(
                name="output_length_level",
                annotation=_categorical_int_annotation(output_options),
                default=str(output_options[min(2, len(output_options) - 1)]),
                convert_with="int",
            )
        )
    return tuple(params)


def _params_for_task(row: dict[str, object], task: TaskKind) -> tuple[ParamSpec, ...]:
    if task in BASE_MODEL_TASKS:
        return _base_model_params(row, task)
    return PARAMS_BY_TASK[task]


def _tags_for(task: TaskKind, model_name: str, *, is_heavy: bool) -> tuple[str, ...]:
    tags = ["transformers", TAG_BY_TASK[task]]
    family_tag = FAMILY_TAG_BY_TASK[task]
    if family_tag:
        tags.append(family_tag)
    if task == "embedding":
        tags.append("classification-base-model")
    if task == "text-generation":
        tags.extend(("generation-base-model", "causal-lm-base-model"))
    if task == "text-generation-conditional":
        tags.extend(("generation-base-model", "seq2seq-base-model"))
    if task == "text-classification":
        tags.append("text-classification")
    tags.extend(_semantic_tags_for_model(task=task, model_name=model_name))
    if is_heavy:
        tags.append("heavy")
    return tuple(dict.fromkeys(tags))


def _semantic_tags_for_model(task: TaskKind, model_name: str) -> tuple[str, ...]:
    lower_model_name = model_name.lower()
    tags: list[str] = []

    if "modernbert" in lower_model_name:
        tags.append("modernbert-family")
    elif "roberta" in lower_model_name:
        tags.append("roberta-family")
    elif "albert" in lower_model_name:
        tags.append("albert-family")
    elif "deberta" in lower_model_name:
        tags.append("deberta-family")
    elif "electra" in lower_model_name:
        tags.append("electra-family")
    elif "/e5" in lower_model_name or "e5-" in lower_model_name:
        tags.append("e5-family")
    elif "sentence-transformers" in lower_model_name or "embed" in lower_model_name:
        tags.append("sentence-transformer-family")
    elif "bert" in lower_model_name:
        tags.append("bert-family")

    if "flan-t5" in lower_model_name:
        tags.append("flan-t5-family")
    elif "t5" in lower_model_name:
        tags.append("t5-family")
    elif "bart" in lower_model_name:
        tags.append("bart-family")
    elif "gpt2" in lower_model_name:
        tags.append("gpt2-family")
    elif "phi" in lower_model_name:
        tags.append("phi-family")
    elif "mistral" in lower_model_name or "mixtral" in lower_model_name:
        tags.append("mistral-family")
    elif "qwen" in lower_model_name:
        tags.append("qwen-family")
    elif "deepseek" in lower_model_name:
        tags.append("deepseek-family")

    if "multilingual" in lower_model_name or "xlm-" in lower_model_name:
        tags.append("multilingual")
    elif task == "embedding":
        tags.append("english")

    if any(token in lower_model_name for token in ("xxl", "11b", "14b", "15b", "32b")):
        tags.append("size-xl")
    elif any(token in lower_model_name for token in ("xl", "large", "8b", "7b", "3b")):
        tags.append("size-large")
    elif any(token in lower_model_name for token in ("base", "medium", "mini")):
        tags.append("size-base")
    elif "small" in lower_model_name or "tiny" in lower_model_name:
        tags.append("size-small")

    return tuple(tags)


def _validated_tasks(row: dict[str, object]) -> set[TaskKind]:
    validated = _normalize_task_set(row.get("validated_tasks"))
    status_map = row.get("status_by_task")
    had_status_map = isinstance(status_map, dict)

    if had_status_map:
        for task_raw, status_raw in status_map.items():
            task = _normalize_task(task_raw)
            if task is None:
                continue
            if status_raw == "ok":
                validated.add(task)

    if validated:
        return validated

    if had_status_map:
        return set()

    requested = _normalize_task_set(row.get("requested_tasks"))
    if requested:
        return requested

    return set()


def _class_name_overrides(row: dict[str, object]) -> dict[TaskKind, str]:
    raw = row.get("class_name_by_task")
    if not isinstance(raw, dict):
        return {}

    out: dict[TaskKind, str] = {}
    for task_raw, class_name in raw.items():
        task = _normalize_task(task_raw)
        if task is None:
            continue
        if isinstance(class_name, str) and class_name:
            out[task] = _normalize_override_class_name(class_name)
    return out


def _normalize_override_class_name(class_name: str) -> str:
    for prefix in LEGACY_CLASS_PREFIXES:
        if class_name.startswith(prefix):
            stripped = class_name[len(prefix) :]
            if stripped:
                return stripped
    return class_name


def sorted_specs(
    *,
    manifest_path: Path | None = None,
    tasks: set[TaskKind] | None = None,
    include_heavy: bool = True,
) -> tuple[WrapperSpec, ...]:
    """Return deterministic wrapper specs derived from committed manifest data."""

    rows = load_manifest(manifest_path)
    used_names: set[str] = set()
    specs: list[WrapperSpec] = []
    allowed_tasks = set(ALL_TASKS) if tasks is None else set(tasks)

    def _row_key(row: dict[str, object]) -> str:
        model = row.get("model_id")
        return model if isinstance(model, str) else ""

    for row in sorted(rows, key=_row_key):
        model_name = row.get("model_id")
        if not isinstance(model_name, str) or not model_name:
            continue

        is_heavy = bool(row.get("is_heavy", False))
        if is_heavy and not include_heavy:
            continue

        overrides = _class_name_overrides(row)
        validated = _validated_tasks(row)

        for task in ALL_TASKS:
            if task not in allowed_tasks:
                continue
            if task not in validated:
                continue
            if task in BASE_MODEL_TASKS and not _model_supports_finetune_base_params(
                row
            ):
                continue

            class_name = overrides.get(task, _class_name_from_model(task, model_name))
            class_name = _class_name_with_collision_suffix(
                candidate=class_name,
                task=task,
                model_name=model_name,
                used=used_names,
            )
            used_names.add(class_name)

            specs.append(
                WrapperSpec(
                    class_name=class_name,
                    model_name=model_name,
                    run_kind=task,
                    description=f"{DESCRIPTION_BY_TASK[task]}: {model_name}",
                    tags=_tags_for(task, model_name, is_heavy=is_heavy),
                    params=_params_for_task(row, task),
                    metadata_attrs=wrapper_metadata_attrs(row, task),
                )
            )

    return tuple(sorted(specs, key=lambda spec: spec.class_name))


def wrapper_metadata_attrs(
    row: dict[str, object], task: TaskKind
) -> tuple[tuple[str, object], ...]:
    """Return generated-wrapper metadata attributes for one manifest row/task."""

    parameter_count, context_window = _base_model_metadata(row)

    return (
        ("family", FAMILY_TAG_BY_TASK[task]),
        ("parameter_count", parameter_count),
        ("context_window", context_window),
        (
            "resource_modes_supported",
            list(RESOURCE_MODES_SUPPORTED_BY_TASK[task]),
        ),
    )


def summarize_manifest_rows(
    rows: list[dict[str, object]],
) -> dict[TaskKind, dict[str, int]]:
    """Aggregate status counts per task for reporting."""

    summary: dict[TaskKind, dict[str, int]] = {task: {} for task in ALL_TASKS}

    for row in rows:
        status_by_task = row.get("status_by_task")
        if not isinstance(status_by_task, dict):
            continue

        for task_raw, status_raw in status_by_task.items():
            task = _normalize_task(task_raw)
            if task is None:
                continue
            status = str(status_raw)
            bucket = summary[task]
            bucket[status] = bucket.get(status, 0) + 1

    return summary
