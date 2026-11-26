"""IMDb experiment with train-only search and Hyperpriors heuristic backend.

Run:
  `python -m hypergoal.examples.experiments.imdb_hyperpriors_heuristic`
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..run_cli import parse_example_run_id
from .imdb_experiment_common import (
    DEFAULT_SEED,
    HEURISTIC_HYPERPRIORS_RUN_CONFIG,
    run_imdb_train_only_experiment,
)

RUN_ID = "imdb-experiment-hyperpriors-heuristic"

def run_example(
    *,
    run_id: str = RUN_ID,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Run the heuristic-hyperpriors IMDb experiment profile."""

    return run_imdb_train_only_experiment(
        example_name="imdb_experiment_hyperpriors_heuristic",
        run_id=run_id,
        seed=seed,
        hyperpriors=HEURISTIC_HYPERPRIORS_RUN_CONFIG,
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
