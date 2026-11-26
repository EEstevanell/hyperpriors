"""Twenty Newsgroups experiment with local zip-backed data and Hyperpriors disabled."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from hypergoal.api import RunHyperpriorsConfig

from ..run_cli import parse_example_run_id
from ..twenty_newsgroups_data import (
    TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
    load_twenty_newsgroups_benchmark,
)
from .text_classification_experiment_common import (
    DEFAULT_SEED,
    run_text_classification_train_only_experiment,
)

RUN_ID = "twenty-newsgroups-experiment-no-hyperpriors"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_train_only_experiment(
        example_name="twenty_newsgroups_experiment_no_hyperpriors",
        dataset_name="twenty-newsgroups",
        dataset_description=TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
        load_dataset=load_twenty_newsgroups_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=RunHyperpriorsConfig(enabled=False),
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
