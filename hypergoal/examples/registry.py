"""Curated examples registry for `hypergoal examples ...` CLI commands."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class ExampleSpec:
    """Immutable metadata describing one supported CLI example entrypoint."""

    name: str
    description: str
    entry_module: str
    entry_callable: str
    default_run_id: str
    supports_args_passthrough: bool
    requires: tuple[str, ...]
    install_hints: tuple[str, ...]


_IMDB_REQUIRES = ("hypergoal_sklearn", "hypergoal_nltk", "datasets")
_IMDB_LLM_REQUIRES = (*_IMDB_REQUIRES, "openai", "jsonschema")
_IMDB_INSTALL_HINTS = (
    "python scripts/install_contrib.py --contrib sklearn --contrib nltk",
    "conda env update -f environment.contrib.sklearn.yml --prune",
    "conda env update -f environment.contrib.nltk.yml --prune",
)
_IMDB_LLM_INSTALL_HINTS = (*_IMDB_INSTALL_HINTS, "pip install 'hypergoal[llm]'")
_TEXT_CLASS_REQUIRES = ("hypergoal_sklearn", "hypergoal_nltk")
_TEXT_CLASS_LLM_REQUIRES = (*_TEXT_CLASS_REQUIRES, "openai", "jsonschema")
_TEXT_CLASS_INSTALL_HINTS = _IMDB_INSTALL_HINTS
_TRANSFORMERS_INSTALL_HINTS = (
    "conda env update -f environment.yml --prune",
    "python scripts/install_contrib.py --contrib transformers",
    "conda env update -f environment.contrib.transformers.yml --prune",
)
_TRANSFORMERS_FINETUNE_INSTALL_HINTS = (
    *_TRANSFORMERS_INSTALL_HINTS,
    "pip install -e ./hypergoal_transformers[finetune]",
)
_TRANSFORMERS_FINETUNE_REQUIRES = ("hypergoal_transformers",)
_TRANSFORMERS_FINETUNE_LLM_REQUIRES = (
    *_TRANSFORMERS_FINETUNE_REQUIRES,
    "openai",
    "jsonschema",
)
_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES = ("hypergoal_transformers", "datasets")
_TRANSFORMERS_FINETUNE_DATASETS_LLM_REQUIRES = (
    *_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
    "openai",
    "jsonschema",
)
_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS = (
    *_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    "pip install 'hypergoal[llm]'",
)
_TRANSFORMERS_SKLEARN_INSTALL_HINTS = (
    "python scripts/install_contrib.py --contrib sklearn --contrib transformers",
    "conda env update -f environment.contrib.sklearn.yml --prune",
    "conda env update -f environment.contrib.transformers.yml --prune",
)
_TEXT_CLASS_LLM_INSTALL_HINTS = (
    *_TEXT_CLASS_INSTALL_HINTS,
    "pip install 'hypergoal[llm]'",
)
_TEXT_CLASS_COMBINED_REQUIRES = (*_TEXT_CLASS_REQUIRES, "hypergoal_transformers")
_TEXT_CLASS_COMBINED_LLM_REQUIRES = (
    *_TEXT_CLASS_COMBINED_REQUIRES,
    "openai",
    "jsonschema",
)
_IMDB_COMBINED_REQUIRES = (*_IMDB_REQUIRES, "hypergoal_transformers")
_IMDB_COMBINED_LLM_REQUIRES = (
    *_IMDB_COMBINED_REQUIRES,
    "openai",
    "jsonschema",
)
_TEXT_CLASS_COMBINED_INSTALL_HINTS = (
    *_TEXT_CLASS_INSTALL_HINTS,
    *_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
)
_TEXT_CLASS_COMBINED_LLM_INSTALL_HINTS = (
    *_TEXT_CLASS_COMBINED_INSTALL_HINTS,
    "pip install 'hypergoal[llm]'",
)
_IMDB_COMBINED_INSTALL_HINTS = (
    *_IMDB_INSTALL_HINTS,
    *_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
)
_IMDB_COMBINED_LLM_INSTALL_HINTS = (
    *_IMDB_COMBINED_INSTALL_HINTS,
    "pip install 'hypergoal[llm]'",
)


def _combined_experiment_specs() -> tuple[ExampleSpec, ...]:
    datasets = (
        ("ag_news", "AG News", "ag-news", False),
        ("imdb", "IMDb", "imdb", True),
        ("liar", "LIAR", "liar", False),
        ("sst2", "SST-2", "sst2", False),
    )
    approaches = (
        (
            "hyperpriors_heuristic",
            "hyperpriors-heuristic",
            "Hyperpriors single-chunk heuristic backend",
            False,
        ),
        (
            "hyperpriors_hierarchical",
            "hyperpriors-hierarchical",
            "hierarchical Hyperpriors",
            True,
        ),
        (
            "hyperpriors_llm",
            "hyperpriors-llm",
            "Hyperpriors single-chunk LLM backend",
            True,
        ),
        (
            "hyperpriors_hierarchical_glm",
            "hyperpriors-hierarchical-glm",
            "hierarchical Hyperpriors driven by GLM-5.3-Flash",
            True,
        ),
        (
            "hyperpriors_hierarchical_redacted",
            "hyperpriors-hierarchical-redacted",
            "hierarchical Hyperpriors and a de-identified dataset description",
            True,
        ),
        ("no_hyperpriors", "no-hyperpriors", "Hyperpriors disabled", False),
    )
    specs: list[ExampleSpec] = []
    for module_prefix, label, run_prefix, needs_datasets in datasets:
        for suffix, run_suffix, approach_description, needs_llm in approaches:
            requires = (
                _IMDB_COMBINED_LLM_REQUIRES
                if needs_datasets and needs_llm
                else (
                    _IMDB_COMBINED_REQUIRES
                    if needs_datasets
                    else (
                        _TEXT_CLASS_COMBINED_LLM_REQUIRES
                        if needs_llm
                        else _TEXT_CLASS_COMBINED_REQUIRES
                    )
                )
            )
            install_hints = (
                _IMDB_COMBINED_LLM_INSTALL_HINTS
                if needs_datasets and needs_llm
                else (
                    _IMDB_COMBINED_INSTALL_HINTS
                    if needs_datasets
                    else (
                        _TEXT_CLASS_COMBINED_LLM_INSTALL_HINTS
                        if needs_llm
                        else _TEXT_CLASS_COMBINED_INSTALL_HINTS
                    )
                )
            )
            name = f"{module_prefix}_combined_experiment_{suffix}"
            specs.append(
                ExampleSpec(
                    name=name,
                    description=(
                        f"Combined {label} benchmark experiment over sklearn+nltk "
                        "plus encoder-classifier finetune search with "
                        f"{approach_description}."
                    ),
                    entry_module=f"hypergoal.examples.experiments.{name}",
                    entry_callable="main",
                    default_run_id=f"{run_prefix}-combined-experiment-{run_suffix}",
                    supports_args_passthrough=True,
                    requires=requires,
                    install_hints=install_hints,
                )
            )
    return tuple(specs)


def _dilution_experiment_specs() -> tuple[ExampleSpec, ...]:
    """Entry points for the dilution search space.

    The space is the combined space plus precomposed sklearn pipelines; entry points
    exist for no-hyperpriors, heuristic and hierarchical.
    """

    datasets = (
        ("ag_news", "AG News", "ag-news", False),
        ("imdb", "IMDb", "imdb", True),
        ("liar", "LIAR", "liar", False),
        ("sst2", "SST-2", "sst2", False),
    )
    approaches = (
        (
            "hyperpriors_heuristic",
            "hyperpriors-heuristic",
            "Hyperpriors single-chunk heuristic backend",
            False,
        ),
        (
            "hyperpriors_hierarchical",
            "hyperpriors-hierarchical",
            "hierarchical Hyperpriors",
            True,
        ),
        ("no_hyperpriors", "no-hyperpriors", "Hyperpriors disabled", False),
    )
    specs: list[ExampleSpec] = []
    for module_prefix, label, run_prefix, needs_datasets in datasets:
        for suffix, run_suffix, approach_description, needs_llm in approaches:
            requires = (
                _IMDB_COMBINED_LLM_REQUIRES
                if needs_datasets and needs_llm
                else (
                    _IMDB_COMBINED_REQUIRES
                    if needs_datasets
                    else (
                        _TEXT_CLASS_COMBINED_LLM_REQUIRES
                        if needs_llm
                        else _TEXT_CLASS_COMBINED_REQUIRES
                    )
                )
            )
            install_hints = (
                _IMDB_COMBINED_LLM_INSTALL_HINTS
                if needs_datasets and needs_llm
                else (
                    _IMDB_COMBINED_INSTALL_HINTS
                    if needs_datasets
                    else (
                        _TEXT_CLASS_COMBINED_LLM_INSTALL_HINTS
                        if needs_llm
                        else _TEXT_CLASS_COMBINED_INSTALL_HINTS
                    )
                )
            )
            name = f"{module_prefix}_dilution_experiment_{suffix}"
            specs.append(
                ExampleSpec(
                    name=name,
                    description=(
                        f"Dilution {label} benchmark experiment over sklearn+nltk "
                        "plus encoder-classifier finetune plus 36 precomposed "
                        f"classical wrappers with {approach_description}."
                    ),
                    entry_module=f"hypergoal.examples.experiments.{name}",
                    entry_callable="main",
                    default_run_id=f"{run_prefix}-dilution-experiment-{run_suffix}",
                    supports_args_passthrough=True,
                    requires=requires,
                    install_hints=install_hints,
                )
            )
    return tuple(specs)


_EXAMPLE_SPECS: tuple[ExampleSpec, ...] = (
    *_combined_experiment_specs(),
    *_dilution_experiment_specs(),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_heuristic",
        description="Train-only AG News benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_rules",
        description="Train-only AG News benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_rules",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_rules_online",
        description="Train-only AG News benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_hierarchical",
        description="Train-only AG News benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only AG News benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_hierarchical_redacted",
        description=(
            "Train-only AG News benchmark experiment with Hyperpriors hierarchical "
            "backend and a de-identified dataset description."
        ),
        entry_module=(
            "hypergoal.examples.experiments.ag_news_hyperpriors_hierarchical_redacted"
        ),
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_hyperpriors_llm",
        description="Train-only AG News benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.ag_news_hyperpriors_llm",
        entry_callable="main",
        default_run_id="ag-news-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_experiment_no_hyperpriors",
        description="Train-only AG News benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.ag_news_no_hyperpriors",
        entry_callable="main",
        default_run_id="ag-news-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_hyperpriors_heuristic",
        description="Benchmark-clean AG News encoder-classifier finetune experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_hyperpriors_hierarchical",
        description="Benchmark-clean AG News encoder-classifier finetune experiment with hierarchical Hyperpriors.",
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_hyperpriors_hierarchical_redacted",
        description="Benchmark-clean AG News encoder-classifier finetune experiment with hierarchical Hyperpriors, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Benchmark-clean AG News encoder-classifier finetune experiment with "
            "hierarchical Hyperpriors driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_hyperpriors_llm",
        description="Benchmark-clean AG News encoder-classifier finetune experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_hyperpriors_llm",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="ag_news_encoder_finetune_experiment_no_hyperpriors",
        description="Benchmark-clean AG News encoder-classifier finetune experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.ag_news_encoder_finetune_no_hyperpriors",
        entry_callable="main",
        default_run_id="ag-news-encoder-finetune-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="cnn_dailymail_experiment_finetune",
        description="Finetune-only CNN/DailyMail benchmark experiment over transformer text-generation pipelines.",
        entry_module="hypergoal.examples.experiments.cnn_dailymail_finetune",
        entry_callable="main",
        default_run_id="cnn-dailymail-experiment-finetune",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="e2e_nlg_experiment_finetune",
        description="Finetune-only E2E NLG benchmark experiment over transformer text-generation pipelines.",
        entry_module="hypergoal.examples.experiments.e2e_nlg_finetune",
        entry_callable="main",
        default_run_id="e2e-nlg-experiment-finetune",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_heuristic",
        description="Train-only IMDb benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_llm",
        description="Train-only IMDb benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_llm",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical",
        description="Train-only IMDb benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only IMDb benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical_redacted",
        description=(
            "Train-only IMDb benchmark experiment with Hyperpriors hierarchical "
            "backend and a de-identified dataset description."
        ),
        entry_module=(
            "hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_redacted"
        ),
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical_no_verdicts",
        description=(
            "Train-only IMDb ablation experiment withholding validated algorithm "
            "verdicts from the sampler."
        ),
        entry_module=(
            "hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_no_verdicts"
        ),
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical-no-verdicts",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical_no_params",
        description=(
            "Train-only IMDb ablation experiment withholding validated parameter "
            "actions from the sampler."
        ),
        entry_module=(
            "hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_no_params"
        ),
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical-no-params",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_hierarchical_no_memory",
        description=(
            "Train-only IMDb ablation experiment with cross-generation hyperprior "
            "memory disabled."
        ),
        entry_module=(
            "hypergoal.examples.experiments.imdb_hyperpriors_hierarchical_no_memory"
        ),
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-hierarchical-no-memory",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_rules",
        description="Train-only IMDb benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_rules",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_hyperpriors_rules_online",
        description="Train-only IMDb benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.imdb_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="imdb-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_experiment_no_hyperpriors",
        description="Train-only IMDb benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.imdb_no_hyperpriors",
        entry_callable="main",
        default_run_id="imdb-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_hyperpriors_heuristic",
        description="Benchmark-clean IMDb encoder-classifier finetune experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers", "datasets"),
        install_hints=(*_TRANSFORMERS_FINETUNE_INSTALL_HINTS, *_IMDB_INSTALL_HINTS),
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_hyperpriors_hierarchical",
        description="Benchmark-clean IMDb encoder-classifier finetune experiment with hierarchical Hyperpriors.",
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=(
            "hypergoal_transformers",
            "datasets",
            "openai",
            "jsonschema",
        ),
        install_hints=(
            *_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
            *_IMDB_INSTALL_HINTS,
        ),
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_hyperpriors_hierarchical_redacted",
        description="Benchmark-clean IMDb encoder-classifier finetune experiment with hierarchical Hyperpriors, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=(
            "hypergoal_transformers",
            "datasets",
            "openai",
            "jsonschema",
        ),
        install_hints=(
            *_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
            *_IMDB_INSTALL_HINTS,
        ),
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Benchmark-clean IMDb encoder-classifier finetune experiment with "
            "hierarchical Hyperpriors driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=(
            "hypergoal_transformers",
            "datasets",
            "openai",
            "jsonschema",
        ),
        install_hints=(
            *_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
            *_IMDB_INSTALL_HINTS,
        ),
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_hyperpriors_llm",
        description="Benchmark-clean IMDb encoder-classifier finetune experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_hyperpriors_llm",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=(
            "hypergoal_transformers",
            "datasets",
            "openai",
            "jsonschema",
        ),
        install_hints=(
            *_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
            *_IMDB_INSTALL_HINTS,
        ),
    ),
    ExampleSpec(
        name="imdb_encoder_finetune_experiment_no_hyperpriors",
        description="Benchmark-clean IMDb encoder-classifier finetune experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.imdb_encoder_finetune_no_hyperpriors",
        entry_callable="main",
        default_run_id="imdb-encoder-finetune-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers", "datasets"),
        install_hints=(*_TRANSFORMERS_FINETUNE_INSTALL_HINTS, *_IMDB_INSTALL_HINTS),
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_heuristic",
        description="Train-only LIAR benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_rules",
        description="Train-only LIAR benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_rules",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_rules_online",
        description="Train-only LIAR benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_hierarchical",
        description="Train-only LIAR benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only LIAR benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_hierarchical_redacted",
        description=(
            "Train-only LIAR benchmark experiment with Hyperpriors hierarchical "
            "backend and a de-identified dataset description."
        ),
        entry_module=(
            "hypergoal.examples.experiments.liar_hyperpriors_hierarchical_redacted"
        ),
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_hyperpriors_llm",
        description="Train-only LIAR benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.liar_hyperpriors_llm",
        entry_callable="main",
        default_run_id="liar-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_experiment_no_hyperpriors",
        description="Train-only LIAR benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.liar_no_hyperpriors",
        entry_callable="main",
        default_run_id="liar-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_hyperpriors_heuristic",
        description="Benchmark-clean LIAR encoder-classifier finetune experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_hyperpriors_hierarchical",
        description="Benchmark-clean LIAR encoder-classifier finetune experiment with hierarchical Hyperpriors.",
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_hyperpriors_hierarchical_redacted",
        description="Benchmark-clean LIAR encoder-classifier finetune experiment with hierarchical Hyperpriors, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Benchmark-clean LIAR encoder-classifier finetune experiment with "
            "hierarchical Hyperpriors driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_hyperpriors_llm",
        description="Benchmark-clean LIAR encoder-classifier finetune experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_hyperpriors_llm",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="liar_encoder_finetune_experiment_no_hyperpriors",
        description="Benchmark-clean LIAR encoder-classifier finetune experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.liar_encoder_finetune_no_hyperpriors",
        entry_callable="main",
        default_run_id="liar-encoder-finetune-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_heuristic",
        description="Train-only OLID benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_rules",
        description="Train-only OLID benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_rules",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_rules_online",
        description="Train-only OLID benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_hierarchical",
        description="Train-only OLID benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_hierarchical_redacted",
        description="Train-only OLID benchmark experiment with Hyperpriors hierarchical backend, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only OLID benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_hyperpriors_llm",
        description="Train-only OLID benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.olid_hyperpriors_llm",
        entry_callable="main",
        default_run_id="olid-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="olid_experiment_no_hyperpriors",
        description="Train-only OLID benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.olid_no_hyperpriors",
        entry_callable="main",
        default_run_id="olid-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_heuristic",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_rules",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_rules",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_rules_online",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_hierarchical",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_hierarchical_redacted",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors hierarchical backend, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only TREC-6 benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_hyperpriors_llm",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.trec6_hyperpriors_llm",
        entry_callable="main",
        default_run_id="trec-6-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="trec6_experiment_no_hyperpriors",
        description="Train-only TREC-6 benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.trec6_no_hyperpriors",
        entry_callable="main",
        default_run_id="trec-6-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_heuristic",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_rules",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_rules",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_rules_online",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_hierarchical",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_hierarchical_redacted",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors hierarchical backend, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only Twenty Newsgroups benchmark experiment with Hyperpriors "
            "hierarchical backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_hyperpriors_llm",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_hyperpriors_llm",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="twenty_newsgroups_experiment_no_hyperpriors",
        description="Train-only Twenty Newsgroups benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.twenty_newsgroups_no_hyperpriors",
        entry_callable="main",
        default_run_id="twenty-newsgroups-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_search_sklearn_nltk",
        description="Sklearn + NLTK bounded search on full IMDb dataset.",
        entry_module="hypergoal.examples.imdb_search_sklearn_nltk",
        entry_callable="main",
        default_run_id="imdb-search-sklearn-nltk-full",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_search_sklearn_nltk_single_chunk",
        description="Sklearn + NLTK IMDb search with Hyperpriors Single-Chunk heuristic backend.",
        entry_module="hypergoal.examples.imdb_search_sklearn_nltk_single_chunk",
        entry_callable="main",
        default_run_id="imdb-search-sklearn-nltk-single-chunk",
        supports_args_passthrough=True,
        requires=_IMDB_REQUIRES,
        install_hints=_IMDB_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="imdb_search_sklearn_nltk_single_chunk_llm",
        description="Sklearn + NLTK IMDb search with Hyperpriors Single-Chunk LLM backend.",
        entry_module="hypergoal.examples.imdb_search_sklearn_nltk_single_chunk_llm",
        entry_callable="main",
        default_run_id="imdb-search-sklearn-nltk-single-chunk-llm",
        supports_args_passthrough=True,
        requires=_IMDB_LLM_REQUIRES,
        install_hints=_IMDB_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_finetune_generative_sentiment",
        description="Transformers fine-tune generative sentiment search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_finetune_generative_sentiment",
        entry_callable="main",
        default_run_id="movie-reviews-finetune-generative-search",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=(
            "python scripts/install_contrib.py --contrib transformers",
            "pip install -e ./hypergoal_transformers[finetune]",
            "conda env update -f environment.contrib.transformers.yml --prune",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_finetune_generative_sentiment_single_chunk",
        description="Transformers finetune generative sentiment with Hyperpriors Single-Chunk heuristic backend.",
        entry_module="hypergoal.examples.movie_reviews_finetune_generative_sentiment_single_chunk",
        entry_callable="main",
        default_run_id="movie-reviews-finetune-generative-search-single-chunk",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=(
            "python scripts/install_contrib.py --contrib transformers",
            "pip install -e ./hypergoal_transformers[finetune]",
            "conda env update -f environment.contrib.transformers.yml --prune",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_finetune_generative_sentiment_single_chunk_llm",
        description="Transformers finetune generative sentiment with Hyperpriors Single-Chunk LLM backend.",
        entry_module="hypergoal.examples.movie_reviews_finetune_generative_sentiment_single_chunk_llm",
        entry_callable="main",
        default_run_id="movie-reviews-finetune-generative-search-single-chunk-llm",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers", "openai", "jsonschema"),
        install_hints=(
            "python scripts/install_contrib.py --contrib transformers",
            "pip install -e ./hypergoal_transformers[finetune]",
            "conda env update -f environment.contrib.transformers.yml --prune",
            "pip install 'hypergoal[llm]'",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_finetune_encoder_classifier",
        description="Transformers encoder-classifier fine-tune search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_finetune_encoder_classifier",
        entry_callable="main",
        default_run_id="movie-reviews-finetune-encoder-classifier",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_search_sklearn_nltk",
        description="Sklearn + NLTK bounded search on movie reviews dataset.",
        entry_module="hypergoal.examples.movie_reviews_search_sklearn_nltk",
        entry_callable="main",
        default_run_id="movie-reviews-search-sklearn-nltk",
        supports_args_passthrough=True,
        requires=("hypergoal_sklearn", "hypergoal_nltk"),
        install_hints=(
            "python scripts/install_contrib.py --contrib sklearn --contrib nltk",
            "conda env update -f environment.contrib.sklearn.yml --prune",
            "conda env update -f environment.contrib.nltk.yml --prune",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_search_transformer_embeddings",
        description="Transformer embeddings + sklearn classifier search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_search_transformer_embeddings",
        entry_callable="main",
        default_run_id="movie-reviews-search-transformer-embeddings",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers", "hypergoal_sklearn"),
        install_hints=_TRANSFORMERS_SKLEARN_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_search_sklearn_nltk_single_chunk",
        description="Sklearn + NLTK movie-reviews search with Hyperpriors Single-Chunk heuristic backend.",
        entry_module="hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk",
        entry_callable="main",
        default_run_id="movie-reviews-search-sklearn-nltk-single-chunk",
        supports_args_passthrough=True,
        requires=("hypergoal_sklearn", "hypergoal_nltk"),
        install_hints=(
            "python scripts/install_contrib.py --contrib sklearn --contrib nltk",
            "conda env update -f environment.contrib.sklearn.yml --prune",
            "conda env update -f environment.contrib.nltk.yml --prune",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_search_sklearn_nltk_single_chunk_llm",
        description="Sklearn + NLTK movie-reviews search with Hyperpriors Single-Chunk LLM backend.",
        entry_module="hypergoal.examples.movie_reviews_search_sklearn_nltk_single_chunk_llm",
        entry_callable="main",
        default_run_id="movie-reviews-search-sklearn-nltk-single-chunk-llm",
        supports_args_passthrough=True,
        requires=("hypergoal_sklearn", "hypergoal_nltk", "openai", "jsonschema"),
        install_hints=(
            "python scripts/install_contrib.py --contrib sklearn --contrib nltk",
            "conda env update -f environment.contrib.sklearn.yml --prune",
            "conda env update -f environment.contrib.nltk.yml --prune",
            "pip install 'hypergoal[llm]'",
        ),
    ),
    ExampleSpec(
        name="movie_reviews_zero_shot_decoder_generation",
        description="Transformers decoder-generation zero-shot sentiment search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_zero_shot_decoder_generation",
        entry_callable="main",
        default_run_id="movie-reviews-zero-shot-decoder-generation",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=_TRANSFORMERS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_zero_shot_encoder_decoder_generation",
        description="Transformers encoder-decoder zero-shot sentiment search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_zero_shot_encoder_decoder_generation",
        entry_callable="main",
        default_run_id="movie-reviews-zero-shot-encoder-decoder-generation",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=_TRANSFORMERS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_zero_shot_generative_sentiment",
        description="Transformers zero-shot generative sentiment search on movie reviews.",
        entry_module="hypergoal.examples.movie_reviews_zero_shot_generative_sentiment",
        entry_callable="main",
        default_run_id="movie-reviews-zero-shot-generative-search",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=_TRANSFORMERS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_zero_shot_generative_sentiment_single_chunk",
        description="Transformers zero-shot generative sentiment with Hyperpriors Single-Chunk heuristic backend.",
        entry_module="hypergoal.examples.movie_reviews_zero_shot_generative_sentiment_single_chunk",
        entry_callable="main",
        default_run_id="movie-reviews-zero-shot-generative-search-single-chunk",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers",),
        install_hints=_TRANSFORMERS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="movie_reviews_zero_shot_generative_sentiment_single_chunk_llm",
        description="Transformers zero-shot generative sentiment with Hyperpriors Single-Chunk LLM backend.",
        entry_module="hypergoal.examples.movie_reviews_zero_shot_generative_sentiment_single_chunk_llm",
        entry_callable="main",
        default_run_id="movie-reviews-zero-shot-generative-search-single-chunk-llm",
        supports_args_passthrough=True,
        requires=("hypergoal_transformers", "openai", "jsonschema"),
        install_hints=(*_TRANSFORMERS_INSTALL_HINTS, "pip install 'hypergoal[llm]'"),
    ),
    ExampleSpec(
        name="squad_v2_experiment_hyperpriors_heuristic",
        description="SQuAD v2 text-generation benchmark experiment with Hyperpriors single-chunk heuristic backend over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.squad_v2_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="squad-v2-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="squad_v2_experiment_hyperpriors_hierarchical",
        description="SQuAD v2 text-generation benchmark experiment with hierarchical Hyperpriors over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.squad_v2_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="squad-v2-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="squad_v2_experiment_hyperpriors_llm",
        description="SQuAD v2 text-generation benchmark experiment with Hyperpriors single-chunk LLM backend over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.squad_v2_hyperpriors_llm",
        entry_callable="main",
        default_run_id="squad-v2-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="squad_v2_experiment_no_hyperpriors",
        description="SQuAD v2 text-generation benchmark experiment with Hyperpriors disabled over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.squad_v2_no_hyperpriors",
        entry_callable="main",
        default_run_id="squad-v2-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_heuristic",
        description="Train-only SST-2 benchmark experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_rules",
        description="Train-only SST-2 benchmark experiment with Hyperpriors single-chunk rules backend (static table + online counters + generic parser).",
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_rules",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-rules",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_rules_online",
        description="Train-only SST-2 benchmark experiment with Hyperpriors single-chunk rules_online backend (no static table).",
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_rules_online",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-rules-online",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_hierarchical",
        description="Train-only SST-2 benchmark experiment with Hyperpriors hierarchical backend.",
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Train-only SST-2 benchmark experiment with Hyperpriors hierarchical "
            "backend driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_hierarchical_20b",
        description=(
            "Train-only SST-2 benchmark experiment with Hyperpriors hierarchical "
            "backend driven by gpt-oss-20b."
        ),
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_hierarchical_20b",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-hierarchical-20b",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_hierarchical_redacted",
        description=(
            "Train-only SST-2 benchmark experiment with Hyperpriors hierarchical "
            "backend and a de-identified dataset description."
        ),
        entry_module=(
            "hypergoal.examples.experiments.sst2_hyperpriors_hierarchical_redacted"
        ),
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_hyperpriors_llm",
        description="Train-only SST-2 benchmark experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.sst2_hyperpriors_llm",
        entry_callable="main",
        default_run_id="sst2-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_LLM_REQUIRES,
        install_hints=_TEXT_CLASS_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_experiment_no_hyperpriors",
        description="Train-only SST-2 benchmark experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.sst2_no_hyperpriors",
        entry_callable="main",
        default_run_id="sst2-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TEXT_CLASS_REQUIRES,
        install_hints=_TEXT_CLASS_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_hyperpriors_heuristic",
        description="Benchmark-clean SST-2 encoder-classifier finetune experiment with Hyperpriors single-chunk heuristic backend.",
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_hyperpriors_hierarchical",
        description="Benchmark-clean SST-2 encoder-classifier finetune experiment with hierarchical Hyperpriors.",
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_hyperpriors_hierarchical_redacted",
        description="Benchmark-clean SST-2 encoder-classifier finetune experiment with hierarchical Hyperpriors, using a de-identified dataset description.",
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_hyperpriors_hierarchical_redacted",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-hyperpriors-hierarchical-redacted",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_hyperpriors_hierarchical_glm",
        description=(
            "Benchmark-clean SST-2 encoder-classifier finetune experiment with "
            "hierarchical Hyperpriors driven by GLM-5.3-Flash."
        ),
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_hyperpriors_hierarchical_glm",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-hyperpriors-hierarchical-glm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_hyperpriors_llm",
        description="Benchmark-clean SST-2 encoder-classifier finetune experiment with Hyperpriors single-chunk LLM backend.",
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_hyperpriors_llm",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="sst2_encoder_finetune_experiment_no_hyperpriors",
        description="Benchmark-clean SST-2 encoder-classifier finetune experiment with Hyperpriors disabled.",
        entry_module="hypergoal.examples.experiments.sst2_encoder_finetune_no_hyperpriors",
        entry_callable="main",
        default_run_id="sst2-encoder-finetune-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="xsum_experiment_hyperpriors_heuristic",
        description="XSum text-generation benchmark experiment with Hyperpriors single-chunk heuristic backend over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.xsum_hyperpriors_heuristic",
        entry_callable="main",
        default_run_id="xsum-experiment-hyperpriors-heuristic",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="xsum_experiment_hyperpriors_hierarchical",
        description="XSum text-generation benchmark experiment with hierarchical Hyperpriors over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.xsum_hyperpriors_hierarchical",
        entry_callable="main",
        default_run_id="xsum-experiment-hyperpriors-hierarchical",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="xsum_experiment_hyperpriors_llm",
        description="XSum text-generation benchmark experiment with Hyperpriors single-chunk LLM backend over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.xsum_hyperpriors_llm",
        entry_callable="main",
        default_run_id="xsum-experiment-hyperpriors-llm",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_LLM_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_LLM_INSTALL_HINTS,
    ),
    ExampleSpec(
        name="xsum_experiment_no_hyperpriors",
        description="XSum text-generation benchmark experiment with Hyperpriors disabled over the canonical finetune transformer family.",
        entry_module="hypergoal.examples.experiments.xsum_no_hyperpriors",
        entry_callable="main",
        default_run_id="xsum-experiment-no-hyperpriors",
        supports_args_passthrough=True,
        requires=_TRANSFORMERS_FINETUNE_DATASETS_REQUIRES,
        install_hints=_TRANSFORMERS_FINETUNE_INSTALL_HINTS,
    ),
)

# Every hierarchical arm gains a `_nemotron` twin that differs from it only in the
# advisor LLM (Nemotron-Lightning-3.5-30B-A3B); see the twin modules' docstrings.
_NEMOTRON_SIBLING_EXAMPLE_NAMES: tuple[str, ...] = (
    "ag_news_experiment_hyperpriors_hierarchical",
    "imdb_experiment_hyperpriors_hierarchical",
    "liar_experiment_hyperpriors_hierarchical",
    "sst2_experiment_hyperpriors_hierarchical",
    "olid_experiment_hyperpriors_hierarchical",
    "trec6_experiment_hyperpriors_hierarchical",
    "twenty_newsgroups_experiment_hyperpriors_hierarchical",
    "ag_news_experiment_hyperpriors_hierarchical_redacted",
    "imdb_experiment_hyperpriors_hierarchical_redacted",
    "liar_experiment_hyperpriors_hierarchical_redacted",
    "sst2_experiment_hyperpriors_hierarchical_redacted",
    "imdb_experiment_hyperpriors_hierarchical_no_memory",
    "imdb_experiment_hyperpriors_hierarchical_no_params",
    "imdb_experiment_hyperpriors_hierarchical_no_verdicts",
    "squad_v2_experiment_hyperpriors_hierarchical",
    "xsum_experiment_hyperpriors_hierarchical",
    "ag_news_encoder_finetune_experiment_hyperpriors_hierarchical",
    "ag_news_combined_experiment_hyperpriors_hierarchical",
    "ag_news_dilution_experiment_hyperpriors_hierarchical",
    "imdb_encoder_finetune_experiment_hyperpriors_hierarchical",
    "imdb_combined_experiment_hyperpriors_hierarchical",
    "imdb_dilution_experiment_hyperpriors_hierarchical",
    "liar_encoder_finetune_experiment_hyperpriors_hierarchical",
    "liar_combined_experiment_hyperpriors_hierarchical",
    "liar_dilution_experiment_hyperpriors_hierarchical",
    "sst2_encoder_finetune_experiment_hyperpriors_hierarchical",
    "sst2_combined_experiment_hyperpriors_hierarchical",
    "sst2_dilution_experiment_hyperpriors_hierarchical",
)


def _nemotron_experiment_specs(
    base_specs: tuple[ExampleSpec, ...],
) -> tuple[ExampleSpec, ...]:
    by_name = {spec.name: spec for spec in base_specs}
    return tuple(
        replace(
            sibling,
            name=f"{sibling.name}_nemotron",
            description=(
                f"{sibling.description.rstrip('.')}, advised by "
                "Nemotron-Lightning-3.5-30B-A3B."
            ),
            entry_module=f"{sibling.entry_module}_nemotron",
            default_run_id=f"{sibling.default_run_id}-nemotron",
        )
        for sibling in (by_name[name] for name in _NEMOTRON_SIBLING_EXAMPLE_NAMES)
    )


_EXAMPLE_SPECS = (*_EXAMPLE_SPECS, *_nemotron_experiment_specs(_EXAMPLE_SPECS))

_EXAMPLE_SPECS_BY_NAME = {spec.name: spec for spec in _EXAMPLE_SPECS}


def list_example_specs() -> tuple[ExampleSpec, ...]:
    """Return all registered examples in deterministic name order."""

    return tuple(sorted(_EXAMPLE_SPECS, key=lambda spec: spec.name))


def get_example_spec(name: str) -> ExampleSpec | None:
    """Resolve one example by stable name."""

    return _EXAMPLE_SPECS_BY_NAME.get(name)


def known_example_names() -> tuple[str, ...]:
    """Return all stable example names in deterministic order."""

    return tuple(spec.name for spec in list_example_specs())


__all__ = [
    "ExampleSpec",
    "get_example_spec",
    "known_example_names",
    "list_example_specs",
]
