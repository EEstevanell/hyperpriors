"""AG News encoder-finetune experiment with GLM-5.3-Flash hierarchical Hyperpriors."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..ag_news_data import AG_NEWS_DATASET_DESCRIPTION, load_ag_news_benchmark
from ..run_cli import parse_example_run_id
from .text_classification_encoder_finetune_experiment_common import (
    DEFAULT_SEED,
    GLM_5P3_FLASH_MODEL,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    build_llm_run_config,
    run_text_classification_encoder_finetune_experiment,
)

RUN_ID = "ag-news-encoder-finetune-experiment-hyperpriors-hierarchical-glm"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_classification_encoder_finetune_experiment(
        example_name="ag_news_encoder_finetune_experiment_hyperpriors_hierarchical_glm",
        dataset_name="ag-news",
        dataset_description=AG_NEWS_DATASET_DESCRIPTION,
        load_dataset=load_ag_news_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=AG_NEWS_DATASET_DESCRIPTION, model=GLM_5P3_FLASH_MODEL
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
