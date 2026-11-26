# HyperGOAL: hyperpriors for AutoML

HyperGOAL searches for text-classification pipelines with probabilistic grammatical
evolution. It implements **hyperpriors**: before each generation an advisor (an LLM, a
heuristic or failure rules) proposes actions such as preferring an algorithm or restricting
a hyperparameter range. The runtime validates them and applies the accepted ones to that
generation's sampling only. Only evaluation results update the optimiser's model.

This repository holds the code and run logs of the article *Hyperpriors: Combining LLM
knowledge with search evidence in AutoML for text classification*. HyperGOAL builds on
[AutoGOAL](https://github.com/autogoal/autogoal) and
[XAutoLM](https://github.com/EEstevanell/XAutoLM).

## Installation

Python 3.11 or later.

```bash
git clone https://github.com/EEstevanell/hyperpriors.git
cd hyperpriors
python -m venv .venv && source .venv/bin/activate
pip install -e ".[llm]" -e ./hypergoal_sklearn -e ./hypergoal_nltk
pip install -e ./hypergoal_transformers    # only for the Finetuning and Combined spaces
```

`environment.yml` creates a Conda environment with a CUDA build of PyTorch and all three
algorithm packages.

## Quick start

```bash
python examples/run_imdb.py              # optimiser only
python examples/run_imdb.py --advisor    # with the LLM advisor
```

Module and API runs write their logs to `.hypergoal/runs/<run-id>/`, or to
`$HYPERGOAL_HOME/runs/<run-id>/` when `HYPERGOAL_HOME` is set.

The LLM advisor uses any OpenAI-compatible endpoint. The article used `glm-5p3-flash`
through Fireworks AI:

```bash
export HYPERGOAL_LLM_ENDPOINT_URL=https://api.fireworks.ai/inference/v1
export HYPERGOAL_LLM_MODEL=accounts/fireworks/models/glm-5p3-flash
export HYPERGOAL_LLM_PROVIDER_PROFILE=fireworks
export HYPERGOAL_LLM_API_KEY_ENVS=MY_API_KEY
export MY_API_KEY=...
```

Run logs record the names of the key variables, never their values.

## Reproducing the article's runs

Each run is one module in `hypergoal/examples/experiments/`, named `<dataset>_<suffix>`
(Classical), `<dataset>_encoder_finetune_<suffix>` (Finetuning) or
`<dataset>_combined_experiment_<suffix>` (Combined). Classical uses `ag_news`, `imdb`,
`liar`, `olid`, `sst2`, `trec6` and `twenty_newsgroups`; Finetuning and Combined use
`ag_news`, `imdb`, `liar` and `sst2`.

| Article name | Module suffix |
|---|---|
| advisor-free baseline | `no_hyperpriors` |
| heuristic advisor | `hyperpriors_heuristic` |
| LLM advisor | `hyperpriors_hierarchical_redacted` |
| online rule advisor | `hyperpriors_rules_online` |
| hindsight rule advisor | `hyperpriors_rules` |
| LLM advisor with benchmark-specific description | `hyperpriors_hierarchical` |

The IMDb interventions are `imdb_hyperpriors_hierarchical_no_verdicts`, `_no_params` and
`_no_memory`. For example:

```bash
python -m hypergoal.examples.experiments.liar_hyperpriors_hierarchical_redacted \
    --seed 43 --run-id liar-hierarchical-redacted-seed-43
```

`hypergoal/experiments/suites/` lists the seeds of each dataset and space, and
`hypergoal experiments run-slurm liar/hierarchical-redacted` submits them to SLURM (add
`--dry-run` to print the plan). Submitting needs a SLURM profile for each profile name in
the suite, a `conda` executable, and `FIREWORKS_API_KEY_A` and `FIREWORKS_API_KEY_B` set
for the LLM approaches (see
[`hypergoal/experiments/suites/README.md`](hypergoal/experiments/suites/README.md)). SLURM
runs write to `.hypergoal/runs/<suite>/<approach>/seed-<n>/` under the working directory.
Other modules in the folder are configurations the article does not report.

## Data and run logs

`data/` holds six dataset archives (IMDb is downloaded from the Hugging Face Hub), the
source archive used to rebuild `sst2.zip` and, in `data/runs/`, the logs of the 892
searches reported in the article. See
[`data/README.md`](data/README.md).

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

Two NLTK wrapper checks (`test_hypergoal_nltk_builder_check_passes`,
`test_regenerate_contribs_nltk_check_passes`) depend on the installed NLTK version and fail
with current releases; the shipped wrappers are the ones used for the article's runs.
`--run-examples hypergoal/tests/examples` adds the slower example tests; eight of them assert
an older top-k and recovery contract and fail here as they do in the source repository.

## Citation

```bibtex
@unpublished{hyperpriors,
  title  = {Hyperpriors: Combining LLM knowledge with search evidence in AutoML for text classification},
  author = {Estevanell-Valladares, Ernesto Luis and Guti{\'e}rrez, Yoan and Montoyo, Andr{\'e}s and Almeida-Cruz, Yudivi{\'a}n and Mitkov, Ruslan},
  note   = {Under review},
  year   = {2026}
}
```

## Licence

MIT (see [`LICENSE`](LICENSE)). The dataset archives keep the terms of their original
releases.
