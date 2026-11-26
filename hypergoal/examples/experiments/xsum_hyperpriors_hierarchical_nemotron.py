"""XSum text-generation experiment with hierarchical Hyperpriors.

The advisor LLM is Nemotron-Lightning-3.5-30B-A3B; everything else equals
`xsum_hyperpriors_hierarchical`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..run_cli import parse_example_run_id
from ..xsum_data import XSUM_DATASET_DESCRIPTION, load_xsum_benchmark
from .text_generation_experiment_common import (
    DEFAULT_SEED,
    HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
    NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
    build_llm_run_config,
    run_text_generation_finetune_experiment,
)

RUN_ID = "xsum-experiment-hyperpriors-hierarchical-nemotron"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_generation_finetune_experiment(
        example_name="xsum_experiment_hyperpriors_hierarchical_nemotron",
        protocol_name="xsum",
        dataset_description=XSUM_DATASET_DESCRIPTION,
        load_dataset=load_xsum_benchmark,
        run_id=run_id,
        seed=seed,
        hyperpriors=HIERARCHICAL_HYPERPRIORS_RUN_CONFIG,
        llm=build_llm_run_config(
            dataset_description=XSUM_DATASET_DESCRIPTION,
            model=NEMOTRON_LIGHTNING_3P5_30B_A3B_MODEL,
        ),
        canonical_search_space=True,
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
