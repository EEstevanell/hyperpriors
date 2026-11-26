"""IMDb hierarchical-hyperpriors ablation arm severing cross-generation memory.

The advisor LLM is Nemotron-Lightning-3.5-30B-A3B; everything else equals
`imdb_hyperpriors_hierarchical_no_memory`.

The advisor cascade runs unchanged, but the prior-memory read is disabled
(`hyperpriors.memory.enabled=false`), so every generation's prompts render the
same "No prior continuity records." placeholder as generation 0. The
generation-memory stage still runs and writes its decision artifact; this arm
withholds at prompt injection, not at the sampler.

Run:
  `python -m hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_no_memory_nemotron`
  `python examples/experiments/imdb_hyperpriors_hierarchical_no_memory_nemotron.py`

This experiment expects LLM provider credentials via HyperGOAL config or
`HYPERGOAL_LLM_*` environment variables.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence

from ..run_cli import parse_example_run_id
from ..imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION
from .imdb_experiment_common import (
    DEFAULT_SEED,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    build_llm_run_config,
    run_imdb_train_only_experiment,
)

RUN_ID = "imdb-experiment-hyperpriors-hierarchical-no-memory-nemotron"

NO_MEMORY_RUN_CONFIG = dataclasses.replace(
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    memory_enabled=False,
)


def run_example(
    *,
    run_id: str = RUN_ID,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Run the no-cross-generation-memory ablation IMDb experiment profile."""

    return run_imdb_train_only_experiment(
        example_name="imdb_experiment_hyperpriors_hierarchical_no_memory_nemotron",
        run_id=run_id,
        seed=seed,
        hyperpriors=NO_MEMORY_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION,
            model=NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
        ),
        epsilon_greed=0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", "--run-name", dest="run_id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    run_id = parse_example_run_id(default_run_id=RUN_ID, argv=["--run-id", args.run_id])
    summary = run_example(run_id=run_id, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
