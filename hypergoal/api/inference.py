"""Inference-first API abstractions built on top of canonical pipeline specs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from hypergoal.api.data import parse_fit_data, to_arrow_datasource
from hypergoal.api.data.names import input_column_names
from hypergoal.api.data.validate import validate_fit_semantics
from hypergoal.api.pipeline_codec import PipelineCodec, PipelineSpec
from hypergoal.api.runtime.metrics import resolve_metrics
from hypergoal.core.pipeline import Pipeline
from hypergoal.core.typesystem.base import SemanticType
from hypergoal.runtime.evaluation.binding import bind_metric_arguments
from hypergoal.runtime.evaluation.leakage_guard import (
    guard_eval_targets,
    restore_eval_targets,
)
from hypergoal.types import Target


@dataclass(frozen=True, slots=True)
class TrainedPipeline:
    """Explicitly refit pipeline ready for prediction/scoring."""

    pipeline: Pipeline
    input_types: tuple[type[SemanticType], ...]
    output_type: type[SemanticType]
    default_metric_names: tuple[str, ...] = ()

    def predict(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
    ) -> object:
        """Run prediction from raw user data using API data normalization."""

        root_values = _normalize_root_values(
            inputs=inputs,
            X=X,
            y=None,
            input_types=self.input_types,
            output_type=self.output_type,
            include_target=False,
            require_target=False,
            context="predict",
        )
        values = self.pipeline.eval().run(root_values=root_values)
        return _pick_output_value(values=values, output_type=self.output_type)

    def score(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
        metrics: Sequence[str] = (),
    ) -> dict[str, float]:
        """Evaluate a trained pipeline on a held-out split."""

        metric_names = _resolve_metric_names(
            metrics=metrics,
            defaults=self.default_metric_names,
            context="score",
        )
        root_values = _normalize_root_values(
            inputs=inputs,
            X=X,
            y=y,
            input_types=self.input_types,
            output_type=self.output_type,
            include_target=True,
            require_target=True,
            context="score",
        )

        guarded_root_values, true_targets = guard_eval_targets(
            root_values,
            context="score",
        )
        values = self.pipeline.eval().run(root_values=guarded_root_values)
        restore_eval_targets(values, true_targets)

        metric_specs = resolve_metrics(metric_names)
        out: dict[str, float] = {}
        for spec in metric_specs:
            metric_fn = spec.resolve()
            score = metric_fn(**bind_metric_arguments(spec=spec, values=values))
            out[spec.name] = float(score)
        return out


@dataclass(frozen=True, slots=True)
class PipelineCandidate:
    """Manifest-backed candidate that can be refit/evaluated on demand."""

    evaluation_id: str
    generation: int
    fitness: tuple[float, ...]
    front: int
    pipeline_hash: str
    pipeline_repr: str
    spec: PipelineSpec
    source: str = "unknown"
    _input_types: tuple[type[SemanticType], ...] = field(
        repr=False,
        default=(),
    )
    _output_type: type[SemanticType] | None = field(
        repr=False,
        default=None,
    )
    _default_metric_names: tuple[str, ...] = field(
        repr=False,
        default=(),
    )

    def refit(
        self,
        *inputs: object,
        X: object | tuple[object, ...] | None = None,
        y: object | None = None,
    ) -> TrainedPipeline:
        """Refit this candidate on user-provided data and return trained wrapper."""

        input_types, output_type = self._require_runtime_types()
        root_values = _normalize_root_values(
            inputs=inputs,
            X=X,
            y=y,
            input_types=input_types,
            output_type=output_type,
            include_target=True,
            require_target=False,
            context="refit",
        )
        pipeline = PipelineCodec.from_spec(self.spec)
        pipeline.reset().train()
        pipeline.run(root_values=root_values)
        return TrainedPipeline(
            pipeline=pipeline,
            input_types=input_types,
            output_type=output_type,
            default_metric_names=self._default_metric_names,
        )

    def evaluate(
        self,
        X_train: object | tuple[object, ...],
        y_train: object | None,
        X_test: object | tuple[object, ...],
        y_test: object | None,
        metrics: Sequence[str] = (),
    ) -> dict[str, float]:
        """Refit on train split, then score on held-out split."""

        trained = self.refit(X=X_train, y=y_train)
        metric_names = _resolve_metric_names(
            metrics=metrics,
            defaults=self._default_metric_names,
            context="evaluate",
        )
        return trained.score(X=X_test, y=y_test, metrics=metric_names)

    def _require_runtime_types(
        self,
    ) -> tuple[tuple[type[SemanticType], ...], type[SemanticType]]:
        if not self._input_types:
            raise ValueError(
                "PipelineCandidate is missing runtime input_types context."
            )
        if self._output_type is None:
            raise ValueError(
                "PipelineCandidate is missing runtime output_type context."
            )
        return self._input_types, self._output_type


def _resolve_metric_names(
    *,
    metrics: Sequence[str],
    defaults: tuple[str, ...],
    context: str,
) -> tuple[str, ...]:
    selected = tuple(metrics) if metrics else defaults
    if not selected:
        raise ValueError(
            f"{context} requires at least one metric. "
            "Pass metrics=[...] or provide default objective metadata."
        )
    for index, metric_name in enumerate(selected):
        if not isinstance(metric_name, str) or not metric_name:
            raise ValueError(f"metrics[{index}] must be a non-empty metric name.")
    return tuple(dict.fromkeys(selected))


def _normalize_root_values(
    *,
    inputs: tuple[object, ...],
    X: object | tuple[object, ...] | None,
    y: object | None,
    input_types: tuple[type[SemanticType], ...],
    output_type: type[SemanticType],
    include_target: bool,
    require_target: bool,
    context: str,
) -> dict[type[SemanticType], object]:
    parsed = parse_fit_data(
        inputs=inputs,
        X=X,
        y=y,
        n_inputs=len(input_types),
    )
    data = to_arrow_datasource(
        parsed,
        input_types=input_types,
        output_type=output_type,
    )
    validate_fit_semantics(
        data=data,
        input_types=input_types,
        output_type=output_type,
    )

    roots: dict[type[SemanticType], object] = {}
    for column_name, semantic_type in zip(
        input_column_names(len(input_types)),
        input_types,
        strict=True,
    ):
        roots[semantic_type] = list(data.column(column_name))

    has_target = "target" in data.column_names
    if include_target and has_target:
        roots[Target[output_type]] = list(data.column("target"))
    elif require_target:
        raise ValueError(
            f"{context} requires target labels (`y` or dataset target column)."
        )
    return roots


def _pick_output_value(
    *,
    values: Mapping[type, object],
    output_type: type[SemanticType],
) -> object:
    compatible = [
        semantic_type
        for semantic_type in values
        if isinstance(semantic_type, type) and issubclass(semantic_type, output_type)
    ]
    if not compatible:
        raise TypeError(
            "Pipeline output does not contain a value compatible with "
            f"{output_type!r}."
        )
    chosen = _pick_most_specific(output_type=output_type, candidates=compatible)
    return values[chosen]


def _pick_most_specific(
    *, output_type: type[SemanticType], candidates: list[type]
) -> type:
    if len(candidates) == 1:
        return candidates[0]
    most_specific = [
        candidate
        for candidate in candidates
        if all(
            issubclass(candidate, other)
            for other in candidates
            if other is not candidate
        )
    ]
    if len(most_specific) == 1:
        return most_specific[0]
    candidate_names = ", ".join(repr(candidate) for candidate in candidates)
    raise TypeError(
        f"Ambiguous output resolution for {output_type!r}. Candidates: {candidate_names}."
    )
