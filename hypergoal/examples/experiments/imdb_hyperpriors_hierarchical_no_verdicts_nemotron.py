"""IMDb hierarchical-hyperpriors ablation arm withholding algorithm verdicts.

The advisor LLM is Nemotron-Lightning-3.5-30B-A3B; everything else equals
`imdb_hyperpriors_hierarchical_no_verdicts`.

The advisor cascade runs unchanged (same prompts, same LLM calls, same
validation), but validated algorithm-verdict actions are deliberately not
applied to the sampler (`hyperpriors.ablation.withhold="algorithm-verdicts"`).

Run:
  `python -m hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_no_verdicts_nemotron`
  `python examples/experiments/imdb_hyperpriors_hierarchical_no_verdicts_nemotron.py`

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

RUN_ID = "imdb-experiment-hyperpriors-hierarchical-no-verdicts-nemotron"

NO_VERDICTS_RUN_CONFIG = dataclasses.replace(
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    ablation_withhold="algorithm-verdicts",
)


def run_example(
    *,
    run_id: str = RUN_ID,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Run the no-algorithm-verdicts ablation IMDb experiment profile."""

    return run_imdb_train_only_experiment(
        example_name="imdb_experiment_hyperpriors_hierarchical_no_verdicts_nemotron",
        run_id=run_id,
        seed=seed,
        hyperpriors=NO_VERDICTS_RUN_CONFIG,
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
