"""IMDb experiment with GLM-5.3-Flash hierarchical Hyperpriors.

Run:
  `python -m hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_glm`
  `python examples/experiments/imdb_hyperpriors_hierarchical_glm.py`

This experiment expects LLM provider credentials via HyperGOAL config or
`HYPERGOAL_LLM_*` environment variables.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION
from ..run_cli import parse_example_run_id
from .imdb_experiment_common import (
    DEFAULT_SEED,
    GLM_5P3_FLASH_MODEL,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    build_llm_run_config,
    run_imdb_train_only_experiment,
)

RUN_ID = "imdb-experiment-hyperpriors-hierarchical-glm"


def run_example(
    *,
    run_id: str = RUN_ID,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Run the hierarchical-hyperpriors IMDb experiment profile with GLM-5.3-Flash."""

    return run_imdb_train_only_experiment(
        example_name="imdb_experiment_hyperpriors_hierarchical_glm",
        run_id=run_id,
        seed=seed,
        hyperpriors=HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION,
            model=GLM_5P3_FLASH_MODEL,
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
