"""TREC-6 experiment with local zip-backed data and Hyperpriors rules backend.

The rules backend is deterministic and negatives-only: a static avoidance
table distilled offline from historical failures (supplied via
`hyperpriors.rules_table_path`; the backend ships no data), online failure
counters, and a generic error-message parser. No LLM is used. Identical to the
IMDb `rules` arm under the suite's own budget profile.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..run_cli import parse_example_run_id
from ..trec6_data import TREC6_DATASET_DESCRIPTION, load_trec6_benchmark
from .text_classification_experiment_common import (
    DEFAULT_SEED,
    RULES_HYPERPRIORS_RUN_CONFIG,
    run_text_classification_train_only_experiment,
)

RUN_ID = "trec-6-experiment-hyperpriors-rules"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_train_only_experiment(
        example_name="trec6_experiment_hyperpriors_rules",
        dataset_name="trec-6",
        dataset_description=TREC6_DATASET_DESCRIPTION,
        load_dataset=load_trec6_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=RULES_HYPERPRIORS_RUN_CONFIG,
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
