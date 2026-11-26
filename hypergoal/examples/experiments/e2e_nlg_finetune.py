"""E2E NLG finetune-only text-generation experiment (not used in the paper's experiments)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from ..e2e_nlg_data import E2E_NLG_DATASET_DESCRIPTION, load_e2e_nlg_benchmark
from ..run_cli import parse_example_run_id
from .text_generation_experiment_common import (
    DEFAULT_SEED,
    run_text_generation_finetune_experiment,
)

RUN_ID = "e2e-nlg-experiment-finetune"


def run_example(*, run_id: str = RUN_ID, seed: int = DEFAULT_SEED) -> dict[str, object]:
    return run_text_generation_finetune_experiment(
        example_name="e2e_nlg_experiment_finetune",
        protocol_name="e2e-nlg",
        dataset_description=E2E_NLG_DATASET_DESCRIPTION,
        load_dataset=load_e2e_nlg_benchmark,
        run_id=run_id,
        seed=seed,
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
