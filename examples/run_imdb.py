"""Search for an IMDb sentiment classifier with HyperGOAL.

Usage:
    python examples/run_imdb.py              # optimiser only, no advisor
    python examples/run_imdb.py --advisor    # with the LLM advisor (hyperpriors)

The LLM advisor talks to any OpenAI-compatible endpoint. Set, for example:
    export HYPERGOAL_LLM_ENDPOINT_URL=https://api.fireworks.ai/inference/v1
    export HYPERGOAL_LLM_MODEL=accounts/fireworks/models/glm-5p3-flash
    export HYPERGOAL_LLM_PROVIDER_PROFILE=fireworks
    export MY_API_KEY=...
"""

from __future__ import annotations

import sys

from datasets import load_dataset

from hypergoal.api import (
    AutoML,
    RunConfig,
    RunEvaluationConfig,
    RunHyperpriorsConfig,
    RunIOConfig,
    RunLLMConfig,
    RunSearchConfig,
    SearchSpace,
)
from hypergoal.examples.imdb_data import IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED
from hypergoal.types import Document, Seq, VectorCategorical

SEED = 42
TRAIN_SIZE = 2000  # reviews used for the search; the full split has 25,000
TEST_SIZE = 2000
GENERATIONS = 3
POPULATION = 10

# The description the article's LLM advisor received: it omits the benchmark name.
DESCRIPTION = IMDB_SENTIMENT_DATASET_DESCRIPTION_REDACTED


def load_split(name: str, size: int) -> tuple[list[str], list[str]]:
    split = load_dataset("stanfordnlp/imdb", split=name)
    split = split.shuffle(seed=SEED).select(range(size))
    labels = ["pos" if label == 1 else "neg" for label in split["label"]]
    return list(split["text"]), labels


def main() -> None:
    use_advisor = "--advisor" in sys.argv[1:]
    X_train, y_train = load_split("train", TRAIN_SIZE)
    X_test, y_test = load_split("test", TEST_SIZE)

    if use_advisor:
        # Settings of the article's LLM advisor.
        hyperpriors = RunHyperpriorsConfig(
            enabled=True,
            strategy="hierarchical",
            backend="llm",
            max_algorithm_actions=8,
            max_parameter_actions=16,
            max_focused_clusters=2,
            memory_enabled=True,
            hyperprior_memory_size=5,
        )
        llm = RunLLMConfig(
            dataset_description=DESCRIPTION,
            api_key_envs=["MY_API_KEY"],
            temperature=0.0,
            reasoning_effort="low",
            timeout_s=300.0,
            max_retries=4,
        )
    else:
        hyperpriors = RunHyperpriorsConfig(enabled=False)
        llm = RunLLMConfig()

    automl = AutoML(input_types=[Seq[Document]], output_type=VectorCategorical)
    run = automl.fit(
        X_train,
        y_train,
        objectives=["f1_macro"],
        observables=["accuracy"],
        run=RunConfig(
            io=RunIOConfig(run_id="imdb-example"),
            search=RunSearchConfig(
                search_space=SearchSpace(include_tags=["sklearn", "nltk"]),
                max_generations=GENERATIONS,
                population_size=POPULATION,
                epsilon_greed=0.0,
                search_timeout_s=3600.0,
                random_state=SEED,
            ),
            evaluation=RunEvaluationConfig(
                evaluation_mode="holdout",
                test_size=0.2,
                evaluation_timeout_s=300.0,
            ),
            hyperpriors=hyperpriors,
            llm=llm,
        ),
    )

    best = run.best()
    print("Best pipeline:", best.pipeline_repr)
    print("Validation macro-F1:", best.fitness[0])
    scores = best.evaluate(
        X_train, y_train, X_test, y_test, metrics=["f1_macro", "accuracy"]
    )
    print("Test scores:", scores)
    print("Run logs:", run.run_root)


if __name__ == "__main__":
    main()
