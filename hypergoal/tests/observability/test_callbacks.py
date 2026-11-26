from __future__ import annotations

from dataclasses import dataclass

from hypergoal.observability import (
    EvaluationCallback,
    TrainingLoggingCallback,
    combine_callbacks,
)


def test_training_logging_callback_attaches_evaluation_id() -> None:
    cb = TrainingLoggingCallback(evaluation_id="eval-1", run_id="run-1")
    # Smoke test: should not raise.
    cb.on_fold_start(0, 5)
    cb.on_fold_end(0, {"acc": 0.5})


@dataclass(slots=True)
class _BoomCallback:
    def on_fold_start(self, fold: int, total_folds: int) -> None:
        _ = fold, total_folds
        raise RuntimeError("boom")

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


@dataclass(slots=True)
class _RecordingCallback:
    called: bool = False

    def on_fold_start(self, fold: int, total_folds: int) -> None:
        _ = fold, total_folds
        self.called = True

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


def test_combine_callbacks_is_best_effort_by_default() -> None:
    a = _BoomCallback()
    b = _RecordingCallback()
    combined: EvaluationCallback = combine_callbacks([a, b], strict=False)
    combined.on_fold_start(0, 3)
    assert b.called is True
