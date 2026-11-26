"""Shared base classes for sklearn contrib wrappers."""

from __future__ import annotations

from hypergoal.core.algorithms import AlgorithmBase


class SklearnStatefulWrapper(AlgorithmBase):
    """Stateful sklearn wrapper base.

    Generated wrappers set:
    - self._constructor_kwargs: constructor-domain kwargs for stable replay
    - self._model_cls: sklearn estimator class
    - self._model_kwargs: constructor kwargs for deterministic reset
    - self._model: estimator instance

    And rely on this base class for common mode handling.
    """

    _mode: str
    _constructor_kwargs: dict[str, object]
    _model_cls: type
    _model_kwargs: dict[str, object]
    _model: object

    def train(self) -> None:
        self._mode = "train"

    def eval(self) -> None:
        self._mode = "eval"

    def reset(self) -> None:
        self._mode = "train"
        self._model = self._model_cls(**self._model_kwargs)


__all__ = ["SklearnStatefulWrapper"]
