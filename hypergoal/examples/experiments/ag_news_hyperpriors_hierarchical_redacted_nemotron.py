"""AG News hierarchical-Hyperpriors experiment with a de-identified dataset description.

The advisor LLM is Nemotron-Lightning-3.5-30B-A3B; everything else equals
`ag_news_hyperpriors_hierarchical_redacted`.

This arm is identical to `ag_news_hyperpriors_hierarchical` except that the advisor
prompt receives the redacted dataset description.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..ag_news_data import AG_NEWS_DATASET_DESCRIPTION_REDACTED, load_ag_news_benchmark
from ..run_cli import parse_example_run_id
from .text_classification_experiment_common import (
    DEFAULT_SEED,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    build_llm_run_config,
    run_text_classification_train_only_experiment,
)

RUN_ID = "ag-news-experiment-hyperpriors-hierarchical-redacted-nemotron"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_train_only_experiment(
        example_name="ag_news_experiment_hyperpriors_hierarchical_redacted_nemotron",
        dataset_name="ag-news",
        dataset_description=AG_NEWS_DATASET_DESCRIPTION_REDACTED,
        load_dataset=load_ag_news_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=AG_NEWS_DATASET_DESCRIPTION_REDACTED,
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
