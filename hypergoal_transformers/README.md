# hypergoal-transformers

Optional transformers-backed algorithms for HyperGOAL.

Importing `hypergoal_transformers` triggers `@algorithm` registration for wrappers from:
- `catalog/generated/aggregate.py` (aggregate deterministic builder output)
- `catalog/generated/*.py` (task-specific generated modules)
- `inference/` (hand-written inference-family base wrappers)

Internal package map:

- `catalog/`: manifest helpers, wrapper generation, and committed model metadata
- `catalog/generated/`: committed generated wrapper classes
- `inference/`: direct embedding/classification/generation runtime code
- `finetune/`: trainable classifier, decoder-only, and seq2seq algorithms
- `shared/`: cache and Hugging Face loading helpers used by inference and fine-tuning

Primary transformer family taxonomy:

- `encoder-embedding`: frozen encoder feature extractors returning `MatrixContinuousDense`
- `encoder-classifier`: end-to-end supervised encoder classifiers
- `decoder-generation`: decoder-only text generation
- `encoder-decoder-generation`: seq2seq text generation

The `text-classification` inference wrappers are kept for direct use; the experiments do not
search them.

## Install (editable, local)

From repo root (after installing core):

```bash
pip install -e ./hypergoal_transformers
```

Recommended (backend-aware torch + contrib install):

```bash
python scripts/install_contrib.py --contrib transformers --manager auto --backend auto
```

Or bootstrap a dedicated Conda profile from repo root:

```bash
conda env create -f environment.contrib.transformers.yml
conda activate hypergoal
python scripts/install_contrib.py --contrib transformers --manager auto --backend auto
```

Backend examples:

```bash
python scripts/install_contrib.py --contrib transformers --manager conda --backend mps
python scripts/install_contrib.py --contrib transformers --manager pip --backend cuda
python scripts/install_contrib.py --contrib transformers --manager pip --backend rocm
python scripts/install_contrib.py --contrib transformers --manager auto --backend auto --with-finetune
```

## Model Universe + Manifest

This package separates live discovery from deterministic generation:

- `catalog/data/models_curated.json`: curated model list
- `catalog/data/models_manifest.json`: metadata snapshot used for generation
- `catalog/data/models_manifest_report.md`: task/status coverage report
- `catalog/data/heavy_overrides.json`: force heavy/non-heavy model tags
- `catalog/data/models_metadata_overrides.json`: manual metadata corrections for generation

Refresh manifest from live Hugging Face metadata:

```bash
python scripts/refresh_transformers_manifest.py
```

Dry-run refresh (report to stdout only):

```bash
python scripts/refresh_transformers_manifest.py --dry-run
```

## Regenerate Wrappers (Deterministic)

Regenerate wrappers from committed manifest:

```bash
python hypergoal_transformers/build.py
```

Check that committed generated files are current:

```bash
python hypergoal_transformers/build.py --check
```

Optional build flags:

```bash
python hypergoal_transformers/build.py --exclude-heavy
python hypergoal_transformers/build.py --tasks embedding text-classification text-generation-conditional
python hypergoal_transformers/build.py --manifest hypergoal_transformers/catalog/data/models_manifest.json
```

Regenerate/check both contribs together:

```bash
python scripts/regenerate_contribs.py
python scripts/regenerate_contribs.py --check
```

## Runtime Filtering

Use `list_wrappers()` to get registered transformers wrappers while excluding heavy models by default:

```python
from hypergoal_transformers import list_wrappers

default = list_wrappers()  # excludes heavy
all_wrappers = list_wrappers(include_heavy=True)
text_gen_only = list_wrappers(tasks={"text-generation"}, include_heavy=True)
seq2seq_only = list_wrappers(tasks={"text-generation-conditional"}, include_heavy=True)
```

Generated wrappers also carry family tags, so `SearchSpace(include_tags=[...])` can target:

- `encoder-embedding`
- `decoder-generation`
- `encoder-decoder-generation`

Fine-tune wrappers carry the family tags:

- `encoder-classifier`
- `decoder-generation`
- `encoder-decoder-generation`

## Fine-tuning Wrappers (Optional)

Fine-tuning wrappers are registered separately to keep the default import path inference-first.
They require additional dependencies (currently `peft`).

Fine-tuning wrappers take `base_model=` plus explicit strategy-owned optimisation settings.
The selected generated wrapper owns the model-scoped resource ladder:

- `train_batch_size_level`
- `input_length_level`
- `output_length_level` for generation-capable models

The finetune wrapper owns only optimisation and adaptation knobs, for example:

- `learning_rate`
- `warmup_ratio`
- `gradient_accumulation_steps`
- `optimizer`
- `lr_scheduler`
- `unfreeze_depth_level` for partial fine-tuning
- `adapter_capacity_level`, `lora_dropout`, and `lora_bias` for LoRA
- `generation_temperature`
- `generation_do_sample`

Register fine-tuning wrappers:

```python
import hypergoal_transformers
hypergoal_transformers.register_finetune_wrappers()
```

Or import the opt-in module directly:

```python
import hypergoal_transformers.finetune  # registers fine-tune algorithms
```

Direct construction uses the same boundary:

```python
from hypergoal_transformers.catalog.generated.embedding import (
    DistilBertBaseUncased,
)
from hypergoal_transformers.finetune.classifier import HFTextClassifierFineTuneFull

base_model = DistilBertBaseUncased(
    train_batch_size_level="s",
    input_length_level="12.5%",
)
algo = HFTextClassifierFineTuneFull(
    base_model=base_model,
    learning_rate=5e-5,
    warmup_ratio=0.03,
)
```

In this example, `base_model` selects the pretrained generated wrapper and also carries the
model-owned resource levels. The fine-tune wrapper owns the optimisation policy. Runtime inference
batch sizing is resolved automatically with explicit retry/backoff on memory-feasibility failures;
there is no searched `predict_batch_size`.

## Notes

- Requires optional `torch`, `transformers`, `sentencepiece`, and `protobuf`
  dependencies for full wrapper-family coverage.
- Core `hypergoal` and default `environment.yml` remain independent of transformer deps.
- Gated/private models stay in manifest for visibility and are skipped during wrapper generation.
- Gated models need `HF_TOKEN` or `huggingface-cli login`.
