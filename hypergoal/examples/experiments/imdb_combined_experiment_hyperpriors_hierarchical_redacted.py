"""IMDb combined sklearn+nltk and encoder-finetune experiment with hierarchical Hyperpriors, redacted dataset description.

This arm is identical to `imdb_combined_experiment_hyperpriors_hierarchical` except that
the advisor prompt receives the de-identified dataset description.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED, load_imdb_full
from ..run_cli import parse_example_run_id
from .text_classification_combined_experiment_common import (
    DEFAULT_SEED,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    build_llm_run_config,
    run_text_classification_combined_experiment,
)

RUN_ID = "imdb-combined-experiment-hyperpriors-hierarchical-redacted"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_combined_experiment(
        example_name="imdb_combined_experiment_hyperpriors_hierarchical_redacted",
        dataset_name="imdb",
        dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED,
        load_dataset=load_imdb_full,
        run_id=run_id,
        seed=seed,
        hyperpriors=HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED
        ),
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
