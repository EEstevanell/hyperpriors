"""Refresh transformers manifest from curated models using live Hugging Face metadata."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_MANIFEST_UTILS: ModuleType | None = None


def _load_manifest_utils() -> ModuleType:
    """Load `hypergoal_transformers/catalog/manifest.py` without importing the package.

    `hypergoal_transformers/__init__.py` intentionally enforces optional dependencies
    (torch/transformers) at import time. This script needs access to manifest utilities even when
    those optional deps are not installed, and `--help` must work in that environment.
    """

    global _MANIFEST_UTILS
    if _MANIFEST_UTILS is not None:
        return _MANIFEST_UTILS

    utils_path = REPO_ROOT / "hypergoal_transformers" / "catalog" / "manifest.py"
    spec = importlib.util.spec_from_file_location(
        "_hypergoal_transformers_manifest_standalone",
        utils_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec for {utils_path}.")

    module = importlib.util.module_from_spec(spec)
    # Some stdlib machinery (e.g., dataclasses) expects the module to be present in sys.modules
    # during execution.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _MANIFEST_UTILS = module
    return module


def _all_tasks() -> tuple[str, ...]:
    return cast(tuple[str, ...], _load_manifest_utils().ALL_TASKS)


def _parse_args() -> argparse.Namespace:
    utils = _load_manifest_utils()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curated",
        type=Path,
        default=utils.default_curated_path(),
        help="Path to curated models JSON.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=utils.default_manifest_path(),
        help="Path to output manifest JSON.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=utils.default_manifest_report_path(),
        help="Path to output coverage report markdown.",
    )
    parser.add_argument(
        "--metadata-overrides",
        type=Path,
        default=utils.default_metadata_overrides_path(),
        help="Optional JSON file with manual metadata overrides.",
    )
    parser.add_argument(
        "--heavy-overrides",
        type=Path,
        default=utils.default_heavy_overrides_path(),
        help="Optional JSON file with force_heavy / force_not_heavy lists.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=cast(tuple[str, ...], utils.ALL_TASKS),
        default=None,
        help="Optional subset of tasks to refresh.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Parallel workers for live metadata refresh.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=20.0,
        help="Network timeout for Hugging Face API calls.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write files; print summary only.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_manifest_cache_env() -> None:
    root = Path(tempfile.gettempdir()) / "hypergoal_hf_manifest_cache"
    hub = root / "hub"
    transformers_cache = root / "transformers"
    hub.mkdir(parents=True, exist_ok=True)
    transformers_cache.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(root))
    os.environ.setdefault("HF_HUB_CACHE", str(hub))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hub))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(transformers_cache))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _load_heavy_overrides(path: Path) -> tuple[set[str], set[str]]:
    if not path.exists():
        return set(), set()

    payload = _load_json(path)
    if not isinstance(payload, dict):
        return set(), set()

    force_heavy = payload.get("force_heavy", [])
    force_not = payload.get("force_not_heavy", [])

    heavy = set(x for x in force_heavy if isinstance(x, str))
    not_heavy = set(x for x in force_not if isinstance(x, str))
    return heavy, not_heavy


def _load_metadata_overrides(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}

    payload = _load_json(path)
    if not isinstance(payload, dict):
        return {}

    raw_models = payload.get("models")
    if not isinstance(raw_models, dict):
        return {}

    result: dict[str, dict[str, object]] = {}
    for model_id, metadata in raw_models.items():
        if not isinstance(model_id, str) or not isinstance(metadata, dict):
            continue
        result[model_id] = metadata
    return result


def _infer_heavy(
    model_id: str, *, force_heavy: set[str], force_not_heavy: set[str]
) -> bool:
    if model_id in force_heavy:
        return True
    if model_id in force_not_heavy:
        return False

    lower = model_id.lower()
    if "xxl" in lower:
        return True

    for match in re.finditer(r"(\d{1,3})\s*[bB]", lower):
        try:
            size = int(match.group(1))
        except Exception:
            continue
        if size >= 7:
            return True

    return False


def _task_ok_from_metadata(
    task: str, *, pipeline_tag: str | None, tags: list[str], config: Any
) -> bool:
    tags_lower = {tag.lower() for tag in tags}
    pipeline = (pipeline_tag or "").lower()

    if task == "embedding":
        if pipeline in {"feature-extraction", "sentence-similarity"}:
            return True
        return hasattr(config, "hidden_size")

    if task == "text-classification":
        if pipeline == "text-classification" or "text-classification" in tags_lower:
            return True
        id2label = getattr(config, "id2label", None)
        return isinstance(id2label, dict) and len(id2label) >= 2

    if task == "token-classification":
        if pipeline == "token-classification" or "token-classification" in tags_lower:
            return True
        id2label = getattr(config, "id2label", None)
        if isinstance(id2label, dict):
            values = [str(v) for v in id2label.values()]
            return any(value.startswith(("B-", "I-")) for value in values)
        return False

    if task == "text-generation":
        if pipeline == "text-generation":
            return True
        architectures = [
            str(value) for value in (getattr(config, "architectures", None) or [])
        ]
        if any("causallm" in value.lower() for value in architectures):
            return True
        if bool(getattr(config, "is_encoder_decoder", False)):
            return False
        model_type = str(getattr(config, "model_type", "") or "").lower()
        decoder_like = {
            "gpt2",
            "gptj",
            "gpt_neox",
            "gemma",
            "gemma2",
            "llama",
            "llama4",
            "mistral",
            "mixtral",
            "phi",
            "phi3",
            "qwen2",
            "qwen2_moe",
            "bloom",
            "falcon",
            "mamba",
            "rwkv",
            "deepseek_v3",
            "starcoder2",
            "exaone",
        }
        if model_type in decoder_like:
            return True
        return bool(getattr(config, "is_decoder", False))

    if task == "text-generation-conditional":
        if pipeline in {"text2text-generation", "summarization"} or pipeline.startswith(
            "translation"
        ):
            return True
        if "text2text-generation" in tags_lower or "summarization" in tags_lower:
            return True
        if any(tag.startswith("translation") for tag in tags_lower):
            return True
        architectures = [
            str(value) for value in (getattr(config, "architectures", None) or [])
        ]
        if any("causallm" in value.lower() for value in architectures):
            return False
        if any("seq2seq" in value.lower() for value in architectures):
            return True
        if any("conditionalgeneration" in value.lower() for value in architectures):
            return True
        model_type = str(getattr(config, "model_type", "") or "").lower()
        encoder_decoder_like = {
            "t5",
            "mt5",
            "longt5",
            "umt5",
            "switch_transformers",
            "bart",
            "mbart",
            "pegasus",
            "marian",
            "m2m_100",
            "nllb-moe",
            "blenderbot",
            "blenderbot-small",
            "prophetnet",
        }
        if model_type in encoder_decoder_like:
            return True
        return bool(getattr(config, "is_encoder_decoder", False))

    return False


def _empty_metadata() -> dict[str, object]:
    return {
        "pipeline_tag": None,
        "architectures": [],
        "model_type": None,
        "is_decoder": None,
        "is_encoder_decoder": None,
        "vocab_size": None,
        "hidden_size": None,
        "num_layers": None,
        "num_attention_heads": None,
        "id2label_size": None,
        "parameter_count": None,
        "context_window": None,
    }


def _parameter_count_from_model_info(model_info: object) -> int | None:
    if model_info is None:
        return None

    raw_safetensors = getattr(model_info, "safetensors", None)
    total = getattr(raw_safetensors, "total", None)
    if isinstance(total, int):
        return total
    if isinstance(total, float):
        return int(total)
    if isinstance(raw_safetensors, dict):
        parameters = raw_safetensors.get("parameters")
        if isinstance(parameters, dict):
            total = parameters.get("total")
            if isinstance(total, int):
                return total
            if isinstance(total, float):
                return int(total)

    siblings = getattr(model_info, "siblings", None)
    if isinstance(siblings, list):
        for sibling in siblings:
            if not isinstance(sibling, dict):
                continue
            if sibling.get("rfilename") != "model.safetensors.index.json":
                continue
            metadata = sibling.get("metadata")
            if not isinstance(metadata, dict):
                continue
            total = metadata.get("total")
            if isinstance(total, int):
                return total
            if isinstance(total, float):
                return int(total)
    return None


def _context_window_from_config(config: object) -> int | None:
    for field_name in (
        "max_position_embeddings",
        "n_positions",
        "max_source_positions",
        "max_sequence_length",
    ):
        value = getattr(config, field_name, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _make_row(
    *,
    model_id: str,
    requested_tasks: list[str],
    status_by_task: dict[str, str],
    reason_by_task: dict[str, str],
    validated_tasks: list[str],
    is_gated: bool,
    is_private: bool,
    is_heavy: bool,
    metadata: dict[str, object],
    hf_revision: str | None,
    class_name_by_task: dict[str, str] | None = None,
) -> dict[str, object]:
    row = {
        "model_id": model_id,
        "requested_tasks": requested_tasks,
        "validated_tasks": validated_tasks,
        "status_by_task": status_by_task,
        "reason_by_task": reason_by_task,
        "is_gated": is_gated,
        "is_private": is_private,
        "is_heavy": is_heavy,
        "metadata": metadata,
        "provenance": {
            "source": "curated",
            "refreshed_at_utc": dt.datetime.now(dt.UTC).isoformat(),
            "hf_revision": hf_revision,
        },
    }
    if class_name_by_task:
        row["class_name_by_task"] = class_name_by_task
    return row


def _load_config_with_fallback(model_id: str) -> Any:
    from transformers import AutoConfig

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    attempts: list[dict[str, object]] = [
        {"trust_remote_code": True, "token": token},
        {
            "trust_remote_code": True,
            "token": token,
            "cache_dir": str(Path(tempfile.gettempdir()) / "hypergoal_hf_cache"),
        },
    ]
    last_error: Exception | None = None

    for kwargs in attempts:
        cache_dir = kwargs.get("cache_dir")
        if isinstance(cache_dir, str):
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        try:
            return AutoConfig.from_pretrained(model_id, **kwargs)
        except Exception as exc:
            last_error = exc

    if last_error is None:  # pragma: no cover
        raise RuntimeError(f"Failed to load config for {model_id!r} without an error.")
    raise last_error


def _refresh_one(
    *,
    model: dict[str, object],
    selected_tasks: set[str] | None,
    timeout_sec: float,
    force_heavy: set[str],
    force_not_heavy: set[str],
    metadata_overrides: dict[str, dict[str, object]],
) -> dict[str, object]:
    all_tasks = _all_tasks()
    model_id = model.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"Invalid model entry: {model!r}")

    requested_tasks = model.get("requested_tasks", [])
    if not isinstance(requested_tasks, list):
        requested_tasks = []

    requested: list[str] = []
    for task in requested_tasks:
        if task in all_tasks:
            if selected_tasks is None or task in selected_tasks:
                requested.append(task)

    class_name_by_task_raw = model.get("class_name_by_task")
    class_name_by_task: dict[str, str] = {}
    if isinstance(class_name_by_task_raw, dict):
        for task, value in class_name_by_task_raw.items():
            if task in all_tasks and isinstance(value, str) and value:
                class_name_by_task[task] = value

    is_heavy = _infer_heavy(
        model_id,
        force_heavy=force_heavy,
        force_not_heavy=force_not_heavy,
    )

    if not requested:
        return _make_row(
            model_id=model_id,
            requested_tasks=[],
            validated_tasks=[],
            status_by_task={},
            reason_by_task={},
            is_gated=False,
            is_private=False,
            is_heavy=is_heavy,
            metadata=_empty_metadata(),
            hf_revision=None,
            class_name_by_task=class_name_by_task,
        )

    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Refreshing manifest requires `transformers` and `huggingface_hub`. "
            "Install contrib runtime deps first."
        ) from exc

    api = HfApi()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    status_by_task: dict[str, str] = {}
    reason_by_task: dict[str, str] = {}
    validated_tasks: list[str] = []

    model_info = None
    is_gated = False
    is_private = False

    try:
        model_info = api.model_info(
            model_id,
            timeout=timeout_sec,
            expand=["safetensors"],
            token=token,
        )
    except GatedRepoError:
        is_gated = True
    except RepositoryNotFoundError:
        is_private = True
    except HfHubHTTPError as exc:
        code = getattr(exc.response, "status_code", None)
        if code in {401, 403}:
            is_private = True
        else:
            try:
                model_info = api.model_info(
                    model_id,
                    timeout=timeout_sec,
                    token=token,
                )
            except Exception:
                for task in requested:
                    status_by_task[task] = "validation-error"
                    reason_by_task[task] = f"hf-http-error:{code}"
    except Exception as exc:
        for task in requested:
            status_by_task[task] = "validation-error"
            reason_by_task[task] = f"model-info-error:{type(exc).__name__}"

    if is_gated or is_private:
        status = "gated" if is_gated else "private"
        reason = "gated-repo" if is_gated else "private-or-missing"
        for task in requested:
            status_by_task[task] = status
            reason_by_task[task] = reason
        return _make_row(
            model_id=model_id,
            requested_tasks=requested,
            validated_tasks=[],
            status_by_task=status_by_task,
            reason_by_task=reason_by_task,
            is_gated=is_gated,
            is_private=is_private,
            is_heavy=is_heavy,
            metadata=_empty_metadata(),
            hf_revision=None,
            class_name_by_task=class_name_by_task,
        )

    pipeline_tag = (
        getattr(model_info, "pipeline_tag", None) if model_info is not None else None
    )
    tags = list(getattr(model_info, "tags", []) or []) if model_info is not None else []
    revision = getattr(model_info, "sha", None) if model_info is not None else None
    library_name = (
        str(getattr(model_info, "library_name", "") or "").lower()
        if model_info is not None
        else ""
    )

    tags_lower = {tag.lower() for tag in tags}
    if "saelens" in tags_lower or library_name == "saelens":
        for task in requested:
            status_by_task[task] = "arch-unsupported"
            reason_by_task[task] = "saelens-artifact-not-standard-transformers-model"

        return _make_row(
            model_id=model_id,
            requested_tasks=requested,
            validated_tasks=[],
            status_by_task=status_by_task,
            reason_by_task=reason_by_task,
            is_gated=False,
            is_private=False,
            is_heavy=is_heavy,
            metadata=_empty_metadata(),
            hf_revision=revision,
            class_name_by_task=class_name_by_task,
        )

    config = None
    metadata = _empty_metadata()
    try:
        config = _load_config_with_fallback(model_id)
        parameter_count = _parameter_count_from_model_info(model_info)
        metadata = {
            "pipeline_tag": pipeline_tag,
            "architectures": list(getattr(config, "architectures", []) or []),
            "model_type": getattr(config, "model_type", None),
            "is_decoder": getattr(config, "is_decoder", None),
            "is_encoder_decoder": getattr(config, "is_encoder_decoder", None),
            "vocab_size": getattr(config, "vocab_size", None),
            "hidden_size": getattr(config, "hidden_size", None),
            "num_layers": getattr(config, "num_hidden_layers", None),
            "num_attention_heads": getattr(config, "num_attention_heads", None),
            "id2label_size": len(getattr(config, "id2label", {}) or {}),
            "parameter_count": parameter_count,
            "context_window": _context_window_from_config(config),
        }
    except Exception as exc:
        for task in requested:
            if task in status_by_task:
                continue
            status_by_task[task] = "config-unavailable"
            reason_by_task[task] = f"config-error:{type(exc).__name__}"

    override_metadata = metadata_overrides.get(model_id)
    if override_metadata:
        for key in ("parameter_count", "context_window"):
            if key in override_metadata:
                metadata[key] = override_metadata[key]

    for task in requested:
        if task in status_by_task:
            continue

        if config is None:
            status_by_task[task] = "config-unavailable"
            reason_by_task[task] = "config-missing"
            continue

        if _task_ok_from_metadata(
            task, pipeline_tag=pipeline_tag, tags=tags, config=config
        ):
            status_by_task[task] = "ok"
            reason_by_task[task] = "validated"
            validated_tasks.append(task)
        else:
            status_by_task[task] = "missing-task-head"
            reason_by_task[task] = "metadata-not-compatible"

    return _make_row(
        model_id=model_id,
        requested_tasks=requested,
        validated_tasks=validated_tasks,
        status_by_task=status_by_task,
        reason_by_task=reason_by_task,
        is_gated=False,
        is_private=False,
        is_heavy=is_heavy,
        metadata=metadata,
        hf_revision=revision,
        class_name_by_task=class_name_by_task,
    )


def _render_report(rows: list[dict[str, object]]) -> str:
    utils = _load_manifest_utils()
    all_tasks = _all_tasks()
    summary = utils.summarize_manifest_rows(rows)
    resource_modes_by_task = getattr(utils, "RESOURCE_MODES_SUPPORTED_BY_TASK")
    family_by_task = {
        "embedding": "encoder-embedding",
        "text-classification": "compatibility-only text-classification",
        "token-classification": "token-classifier",
        "text-generation": "decoder-generation",
        "text-generation-conditional": "encoder-decoder-generation",
    }

    lines: list[str] = []
    lines.append("# Transformers Manifest Coverage")
    lines.append("")
    lines.append(f"Rows: {len(rows)}")
    lines.append("")
    lines.append("## Family Mapping")
    lines.append("")
    lines.append("| Task | Primary Family Surface |")
    lines.append("| --- | --- |")
    for task in all_tasks:
        lines.append(f"| {task} | {family_by_task.get(task, task)} |")
    lines.append("")
    lines.append("## Status by Task")
    lines.append("")
    lines.append("| Task | Status | Count |")
    lines.append("| --- | --- | ---: |")

    for task in all_tasks:
        buckets = summary.get(task, {})
        if not buckets:
            lines.append(f"| {task} | (none) | 0 |")
            continue

        for status, count in sorted(buckets.items(), key=lambda kv: kv[0]):
            lines.append(f"| {task} | {status} | {count} |")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- `ok` rows are eligible for wrapper generation.")
    lines.append(
        "- `gated` / `private` rows are retained in manifest but skipped by builder."
    )
    lines.append("- `heavy` tagging is kept in manifest for downstream filtering.")
    lines.append(
        "- Bucket policy: `active` means status=`ok` and not heavy, `heavy` means status=`ok` plus heavy tag, and `inactive` means any non-`ok` status."
    )
    lines.append("")

    lines.append("## Integrable Models (status=ok)")
    lines.append("")
    for task in all_tasks:
        lines.append(f"### {task}")
        items: list[str] = []
        for row in rows:
            model_id = row.get("model_id")
            status_by_task = row.get("status_by_task")
            if not isinstance(model_id, str):
                continue
            if not isinstance(status_by_task, dict):
                continue
            if status_by_task.get(task) == "ok":
                items.append(model_id)

        if not items:
            lines.append("- (none)")
        else:
            for model_id in sorted(items):
                lines.append(f"- `{model_id}`")
        lines.append("")

    lines.append("## Resource Profile")
    lines.append("")
    lines.append("| Model | Task | Family | Params | Context Window | Resource Modes |")
    lines.append("| --- | --- | --- | ---: | ---: | --- |")
    for row in rows:
        model_id = row.get("model_id")
        status_by_task = row.get("status_by_task")
        metadata = row.get("metadata")
        if not isinstance(model_id, str) or not isinstance(status_by_task, dict):
            continue
        if not isinstance(metadata, dict):
            metadata = {}
        parameter_count = metadata.get("parameter_count")
        context_window = metadata.get("context_window")
        for task in all_tasks:
            if status_by_task.get(task) != "ok":
                continue
            family = family_by_task.get(task, task)
            resource_modes = resource_modes_by_task.get(task, ())
            param_text = (
                _format_parameter_count_short(parameter_count)
                if isinstance(parameter_count, int)
                else ""
            )
            context_text = (
                str(context_window) if isinstance(context_window, int) else ""
            )
            lines.append(
                f"| `{model_id}` | {task} | {family} | {param_text} | "
                f"{context_text} | `{list(resource_modes)}` |"
            )
    lines.append("")

    lines.append("## Activation Buckets By Task")
    lines.append("")
    for task in all_tasks:
        lines.append(f"### {task}")
        bucket_rows: list[str] = []
        for row in rows:
            model_id = row.get("model_id")
            status_by_task = row.get("status_by_task")
            reason_by_task = row.get("reason_by_task")
            if not isinstance(model_id, str):
                continue
            if not isinstance(status_by_task, dict):
                continue
            status = status_by_task.get(task)
            if status is None:
                continue
            if status == "ok":
                bucket = "heavy" if bool(row.get("is_heavy", False)) else "active"
            else:
                bucket = "inactive"
            reason = ""
            if isinstance(reason_by_task, dict):
                reason = str(reason_by_task.get(task, ""))
            if reason:
                bucket_rows.append(f"- `{model_id}`: `{bucket}` ({reason})")
            else:
                bucket_rows.append(f"- `{model_id}`: `{bucket}`")
        if not bucket_rows:
            lines.append("- (none)")
        else:
            lines.extend(sorted(bucket_rows))
        lines.append("")

    lines.append("## Non-Integrable Candidates")
    lines.append("")
    for task in all_tasks:
        lines.append(f"### {task}")
        found = False
        for row in rows:
            model_id = row.get("model_id")
            status_by_task = row.get("status_by_task")
            reason_by_task = row.get("reason_by_task")
            if not isinstance(model_id, str):
                continue
            if not isinstance(status_by_task, dict):
                continue
            status = status_by_task.get(task)
            if status in {None, "ok"}:
                continue
            reason = ""
            if isinstance(reason_by_task, dict):
                reason = str(reason_by_task.get(task, ""))
            lines.append(f"- `{model_id}`: `{status}` ({reason})")
            found = True
        if not found:
            lines.append("- (none)")
        lines.append("")

    return "\n".join(lines)


def _format_parameter_count_short(value: int) -> str:
    if value >= 1_000_000_000:
        billions = value / 1_000_000_000
        if billions >= 10:
            return f"{billions:.0f}B"
        return f"{billions:.1f}B"
    millions = value / 1_000_000
    return f"{millions:.0f}M"


def main() -> int:
    args = _parse_args()
    _ensure_manifest_cache_env()

    payload = _load_json(args.curated)
    if not isinstance(payload, dict):
        raise TypeError(f"Curated payload must be object: {args.curated}")

    models = payload.get("models")
    if not isinstance(models, list):
        raise TypeError(f"Curated payload missing `models` list: {args.curated}")

    selected_tasks = None if args.tasks is None else set(args.tasks)
    force_heavy, force_not_heavy = _load_heavy_overrides(args.heavy_overrides)
    metadata_overrides = _load_metadata_overrides(args.metadata_overrides)

    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(args.max_workers, 1)) as pool:
        futures = [
            pool.submit(
                _refresh_one,
                model=model,
                selected_tasks=selected_tasks,
                timeout_sec=args.timeout_sec,
                force_heavy=force_heavy,
                force_not_heavy=force_not_heavy,
                metadata_overrides=metadata_overrides,
            )
            for model in models
            if isinstance(model, dict)
        ]

        for future in as_completed(futures):
            rows.append(future.result())

    rows.sort(key=lambda row: str(row.get("model_id", "")))
    report = _render_report(rows)

    if args.dry_run:
        print(report)
        return 0

    args.manifest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(report, encoding="utf-8")

    print(f"Wrote manifest: {args.manifest} ({len(rows)} rows)")
    print(f"Wrote report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
