"""Leakage hardening utilities for evaluators.

These helpers provide defense-in-depth against accidental label leakage during
validation/test evaluation.

HyperGOAL pipelines receive both inputs and targets as typed roots so that:
- supervised algorithms can fit during TRAIN, and
- metric functions can access y_ref during scoring.

If an algorithm mistakenly fits during EVAL and consumes target labels, it can
produce unrealistically high scores. To make such failures explicit and prevent
"too good to be true" results, evaluators can replace target roots with a guard
value during EVAL and then restore the true targets before metric computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from hypergoal.types import Target


@dataclass(frozen=True, slots=True)
class EvaluationTargetLeakGuard:
    """Value object that fails loudly if an algorithm tries to consume y in EVAL."""

    semantic_type: type
    context: str

    def _fail(self) -> None:
        raise RuntimeError(
            "Evaluation-time leakage guard triggered: an algorithm attempted to consume "
            f"target labels ({self.semantic_type!r}) during {self.context}. "
            "This would leak validation/test labels into the model. "
            "Ensure the algorithm only fits in TRAIN mode and only predicts/transforms "
            "in EVAL mode."
        )

    def __len__(self) -> int:  # pragma: no cover - depends on consumer behavior
        self._fail()

    def __iter__(self):  # pragma: no cover - depends on consumer behavior
        self._fail()

    def __getitem__(self, _):  # pragma: no cover - depends on consumer behavior
        self._fail()

    def __array__(self, *_args, **_kwargs):  # pragma: no cover - numpy protocol
        self._fail()

    def __repr__(self) -> str:
        return f"<EvaluationTargetLeakGuard semantic_type={self.semantic_type!r} context={self.context!r}>"


def guard_eval_targets(
    roots: Mapping[type, object], *, context: str
) -> tuple[dict[type, object], dict[type, object]]:
    """Replace all Target[...] roots with a leak guard.

    Returns:
        (guarded_roots, true_targets)
    """

    guarded: dict[type, object] = dict(roots)
    targets: dict[type, object] = {}
    for semantic_type, value in roots.items():
        if issubclass(semantic_type, Target):
            targets[semantic_type] = value
            guarded[semantic_type] = EvaluationTargetLeakGuard(
                semantic_type=semantic_type,
                context=context,
            )
    return guarded, targets


def restore_eval_targets(
    values: dict[type, object], targets: Mapping[type, object]
) -> None:
    """Restore true targets into a pipeline value store (in-place)."""

    for semantic_type, value in targets.items():
        values[semantic_type] = value
