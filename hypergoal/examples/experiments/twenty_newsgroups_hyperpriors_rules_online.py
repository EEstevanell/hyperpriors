"""Twenty Newsgroups experiment with local zip-backed data and Hyperpriors rules_online backend.

The rules_online backend is the no-hindsight floor of the rules arm: identical
deterministic machinery but without any static table (`hyperpriors.rules_table_path`
must not be set), so all guidance comes from the run's own failures and the
generic error-message parser. No LLM is used. Identical to the IMDb `rules-online`
arm under the suite's own budget profile.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..run_cli import parse_example_run_id
from ..twenty_newsgroups_data import (
    TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
    load_twenty_newsgroups_benchmark,
)
from .text_classification_experiment_common import (
    DEFAULT_SEED,
    RULES_ONLINE_HYPERPRIORS_RUN_CONFIG,
    run_text_classification_train_only_experiment,
)

RUN_ID = "twenty-newsgroups-experiment-hyperpriors-rules-online"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_train_only_experiment(
        example_name="twenty_newsgroups_experiment_hyperpriors_rules_online",
        dataset_name="twenty-newsgroups",
        dataset_description=TWENTY_NEWSGROUPS_DATASET_DESCRIPTION,
        load_dataset=load_twenty_newsgroups_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=RULES_ONLINE_HYPERPRIORS_RUN_CONFIG,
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
