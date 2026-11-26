"""Evaluation-level observability via callbacks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, TypeAlias

_callback_logger = logging.getLogger("hypergoal.observability")


class EvaluationCallback(Protocol):
    """Callback for observing inner evaluation (training, CV folds, epochs)."""

    def on_fold_start(self, fold: int, total_folds: int) -> None: ...
    def on_fold_end(self, fold: int, metrics: dict[str, float]) -> None: ...

    def on_epoch_start(self, epoch: int) -> None: ...
    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None: ...

    def on_validation_start(self) -> None: ...
    def on_validation_end(self, metrics: dict[str, float]) -> None: ...


@dataclass(frozen=True, slots=True)
class NullCallback:
    """No-op callback."""

    def on_fold_start(self, fold: int, total_folds: int) -> None:
        _ = fold, total_folds

    def on_fold_end(self, fold: int, metrics: dict[str, float]) -> None:
        _ = fold, metrics

    def on_epoch_start(self, epoch: int) -> None:
        _ = epoch

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        _ = epoch, metrics

    def on_validation_start(self) -> None:
        return None

    def on_validation_end(self, metrics: dict[str, float]) -> None:
        _ = metrics


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    if not isinstance(level, str):
        raise TypeError(f"level must be int or str (got {type(level)!r}).")
    mapping = logging.getLevelNamesMapping()
    resolved = mapping.get(level.upper())
    if resolved is None:
        raise ValueError(f"Unknown log level: {level!r}.")
    return int(resolved)


@dataclass(frozen=True, slots=True)
class TrainingLoggingCallback:
    """Emit structured logs for training/CV progress."""

    evaluation_id: str
    run_id: str | None = None
    level: int = logging.INFO
    logger_name: str = "hypergoal.runtime.evaluation"

    def __post_init__(self) -> None:
        if not self.evaluation_id:
            raise ValueError("evaluation_id must be a non-empty string.")
        object.__setattr__(self, "level", int(self.level))

    @property
    def _logger(self) -> logging.Logger:
        return logging.getLogger(self.logger_name)

    def _base_extra(self) -> dict[str, object]:
        extra: dict[str, object] = {"evaluation_id": self.evaluation_id}
        if self.run_id is not None:
            extra["run_id"] = self.run_id
        return extra

    def on_fold_start(self, fold: int, total_folds: int) -> None:
        extra = self._base_extra() | {"fold": fold, "total_folds": total_folds}
        self._logger.log(self.level, "fold_start", extra=extra)

    def on_fold_end(self, fold: int, metrics: dict[str, float]) -> None:
        extra = self._base_extra() | {"fold": fold} | dict(metrics)
        self._logger.log(self.level, "fold_end", extra=extra)

    def on_epoch_start(self, epoch: int) -> None:
        # Epoch events can be high volume; defaults are allowed to be configured.
        extra = self._base_extra() | {"epoch": epoch}
        self._logger.log(self.level, "epoch_start", extra=extra)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        extra = self._base_extra() | {"epoch": epoch} | dict(metrics)
        self._logger.log(self.level, "epoch_end", extra=extra)

    def on_validation_start(self) -> None:
        self._logger.log(self.level, "validation_start", extra=self._base_extra())

    def on_validation_end(self, metrics: dict[str, float]) -> None:
        extra = self._base_extra() | dict(metrics)
        self._logger.log(self.level, "validation_end", extra=extra)


@dataclass(frozen=True, slots=True)
class TrainingLoggingCallbackConfig:
    """Serializable config for building a TrainingLoggingCallback in-worker."""

    run_id: str | None = None
    level: int | str = "INFO"


@dataclass(frozen=True, slots=True)
class NullCallbackConfig:
    """Serializable config for building a no-op callback in-worker."""


EvaluationCallbackConfig: TypeAlias = TrainingLoggingCallbackConfig | NullCallbackConfig


def build_callback(
    config: EvaluationCallbackConfig | None, *, evaluation_id: str
) -> EvaluationCallback:
    """Construct a callback from a serializable config.

    This must be called inside an evaluation worker process under `spawn`.
    """

    if config is None:
        return NullCallback()

    if isinstance(config, NullCallbackConfig):
        return NullCallback()

    if isinstance(config, TrainingLoggingCallbackConfig):
        return TrainingLoggingCallback(
            evaluation_id=evaluation_id,
            run_id=config.run_id,
            level=_resolve_level(config.level),
        )

    raise TypeError(f"Unknown EvaluationCallbackConfig: {type(config)!r}.")


@dataclass(frozen=True, slots=True)
class _CompositeEvaluationCallback:
    callbacks: tuple[EvaluationCallback, ...]
    strict: bool

    def _guard(
        self, cb: EvaluationCallback, method: str, fn: Callable[[], None]
    ) -> None:
        try:
            fn()
        except BaseException:
            if self.strict:
                raise
            _callback_logger.exception(
                "callback_error",
                extra={"callback_method": method, "callback_type": type(cb).__name__},
            )

    def on_fold_start(self, fold: int, total_folds: int) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_fold_start",
                lambda cb=cb: cb.on_fold_start(fold, total_folds),
            )

    def on_fold_end(self, fold: int, metrics: dict[str, float]) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_fold_end",
                lambda cb=cb: cb.on_fold_end(fold, metrics),
            )

    def on_epoch_start(self, epoch: int) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_epoch_start",
                lambda cb=cb: cb.on_epoch_start(epoch),
            )

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_epoch_end",
                lambda cb=cb: cb.on_epoch_end(epoch, metrics),
            )

    def on_validation_start(self) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_validation_start",
                lambda cb=cb: cb.on_validation_start(),
            )

    def on_validation_end(self, metrics: dict[str, float]) -> None:
        for cb in self.callbacks:
            self._guard(
                cb,
                "on_validation_end",
                lambda cb=cb: cb.on_validation_end(metrics),
            )


def combine_callbacks(
    callbacks: Sequence[EvaluationCallback] | None, *, strict: bool = False
) -> EvaluationCallback:
    """Compose many callbacks into one."""

    if not callbacks:
        return NullCallback()

    flattened: list[EvaluationCallback] = []
    for cb in callbacks:
        if isinstance(cb, _CompositeEvaluationCallback):
            flattened.extend(cb.callbacks)
        else:
            flattened.append(cb)

    return _CompositeEvaluationCallback(callbacks=tuple(flattened), strict=strict)
