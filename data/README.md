# Data

## Datasets

The experiment modules read six datasets from the zip archives here and check each against
a pinned SHA-256 hash (`hypergoal/examples/local_zip_datasets.py`). IMDb is downloaded from
the Hugging Face Hub as `stanfordnlp/imdb`; the article's runs loaded the same dataset under
its earlier id `imdb`, which recent `huggingface_hub` versions reject.

| Archive | Dataset | Notes |
|---|---|---|
| `ag_news.zip` | AG News (Zhang et al., 2015) | |
| `sst2.zip` | SST-2 (Socher et al., 2013) | GLUE training, development and test partitions; test labels from the treebank trees |
| `liar.zip` | LIAR (Wang, 2017) | |
| `olid.zip` | OLID subtask A (Zampieri et al., 2019) | |
| `trec6.zip` | TREC-6 (Li and Roth, 2002) | |
| `twenty_newsgroups.zip` | 20 Newsgroups (Lang, 1995) | headers, footers and quoted replies removed |

The archives are converted to CSV from the public releases and keep their original terms.
`scripts/build_sst2_official_partitions.py --trees trainDevTestTrees_PTB.zip` rebuilds
`sst2.zip` byte for byte from `sst2-legacy-train-holdout.zip` (GLUE SST-2 as CSV: train
followed by dev, and the unlabelled test sentences) and the treebank's trees archive
(<https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip>). Run it from the
repository root.

## Run logs

`runs/` holds the logs of the 892 searches reported in the article, one zstd archive per
search space and dataset. [`runs/manifest.csv`](runs/manifest.csv) lists every run (archive,
directory, space, dataset, system, seed, termination, evaluations, final-test status and
advisor settings), and `runs/SHA256SUMS` covers the archives.

```bash
zstd -dc data/runs/classical-liar.tar.zst | tar -x -C data/runs   # -> data/runs/classical/<run-id>/
```

| Space | Archives (runs) | Systems |
|---|---|---|
| Classical | ag-news, imdb, liar, sst2 (108 each); olid, trec-6, twenty-newsgroups (60 each) | B, H, L, R-on, R-hs; L-named on the first four; the three interventions on imdb |
| Finetuning | ag-news (33), imdb, liar, sst2 (36 each) | B, H, L |
| Combined | ag-news, imdb, liar (36 each), sst2 (31) | B, H, L |

B: advisor-free baseline. H: heuristic advisor. L: LLM advisor. R-on and R-hs: online and
hindsight rule advisors. L-named: LLM advisor with benchmark-specific description. The
interventions run L-named without algorithm actions (`hierarchical-no-verdicts`),
hyperparameter actions (`hierarchical-no-params`) or continuity summaries
(`hierarchical-no-memory`). Their logs keep the full layout. The action interventions drop
the withheld actions after validation; the continuity intervention still writes
`generation_memory/`, but later prompts receive no continuity records.

- Seeds are 42 to 59 on Classical ag-news, liar and sst2, and 42 to 53 elsewhere.
  Finetuning ag-news has no seed 45; Combined sst2 has no baseline runs for seeds 49 to 53.
- Six Classical runs completed the search but not the final test evaluation (status
  `in_progress` or `failed`, no `summary.json`): the heuristic advisor with seed 47 on
  ag-news and twenty-newsgroups, and on trec-6 the baseline with seeds 43 and 52, the
  online rule advisor with seed 43 and the hindsight rule advisor with seed 53.
- LLM advisor runs used `accounts/fireworks/models/glm-5p3-flash` at temperature zero with
  low reasoning effort. Runs without the LLM advisor record the project's default
  `llm.model` (`gpt-oss-120b`) in `meta/run_config.json`, but never call it. All runs update the optimiser's model once per generation with
  learning factor 0.3.
- Logs are kept as written, except that the home directory of the machine that ran them is
  replaced with `/home/user` and its SLURM profile name with `cluster`.

## Content of one run

```
<run-id>/
  summary.json                    settings, best validation score, final test results
  official_test_results.json      test scores of the top-ranked pipelines, refitted on the training data
  official_test_leaderboard.csv   the same, as a table
  official_test_status.json       status of the final test evaluation
  evidence/gen_NNNN.jsonl         one record per evaluated pipeline: pipeline, hyperparameters,
                                  validation score, time, memory, error type and message
  meta/                           resolved configuration, search space and search summary
  artifacts/                      events, telemetry, errors, probability-model updates and snapshots
  artifacts/hyperpriors/gen_NNNN/ advisor records per generation (advisor runs only)
```

For the LLM advisor, each `gen_NNNN/` holds one directory per call (`cluster_assessment/`,
`cluster_<id>/algorithm_assessment/`, `cluster_<id>/parameter_refinement/` for focused
clusters, `generation_memory/`) with the full prompts, the request parameters, the raw and
parsed response and token usage, plus `compiled_preflight/` and `final/` with the actions
before and after validation and their effect on sampling probabilities. The heuristic and
rule advisors write these validated files directly under `gen_NNNN/`.
