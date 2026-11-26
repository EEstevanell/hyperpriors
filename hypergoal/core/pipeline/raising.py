"""Record of the pipeline step that raised.

`Pipeline.run` attaches a `RaisingStep` to any exception escaping a step's `run`. The record is
diagnostic metadata only: attaching it never replaces, wraps or chains the pipeline's exception.
"""

from __future__ import annotations

from dataclasses import dataclass

from hypergoal.core.algorithms import Algorithm

_RAISING_STEP_ATTR = "_hypergoal_raising_step"


@dataclass(frozen=True, slots=True)
class RaisingStep:
    """Top-level pipeline step whose execution raised, or was running when a limit stopped it.

    Attributes:
        index: 0-based position of the step in `Pipeline.steps` (equal to its index in the
            evidence `pipeline_json["algorithms"]`).
        step: Class name of that top-level step.
        algorithm: Class name of the innermost algorithm whose own code raised. It equals `step`
            when the step itself raised, and also when only the running step is known (a limit
            stopped the worker).
    """

    index: int
    step: str
    algorithm: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"RaisingStep.index must be >= 0 (got {self.index}).")
        if not self.step:
            raise ValueError("RaisingStep.step must be a non-empty class name.")
        if not self.algorithm:
            raise ValueError("RaisingStep.algorithm must be a non-empty class name.")


def annotate_raising_step(exc: BaseException, *, index: int, step: Algorithm) -> None:
    """Attach a `RaisingStep` for `step` (at `index`) to `exc`.

    Never raises: the caller re-raises `exc` unchanged. An outer pipeline annotating the same
    exception overwrites an inner pipeline's record, so the index always refers to the pipeline
    that observed the exception last.
    """

    try:
        name = type(step).__name__
        try:
            algorithm = _innermost_algorithm_name(exc, default=name)
        except Exception:
            # Reading frames can fail while memory is exhausted; the step itself is still known.
            algorithm = name
        setattr(
            exc,
            _RAISING_STEP_ATTR,
            RaisingStep(index=index, step=name, algorithm=algorithm),
        )
    except Exception:
        # Diagnostic metadata only. An exception type that rejects attributes leaves the step
        # unrecorded instead of replacing the pipeline's own exception.
        return


def raising_step_of(exc: BaseException) -> RaisingStep | None:
    """Return the `RaisingStep` attached by `Pipeline.run`, or None when none was recorded."""

    try:
        record = getattr(exc, _RAISING_STEP_ATTR, None)
    except Exception:
        # An exception type with a failing `__getattr__` must not turn a reported failure into
        # a crash of the code reporting it.
        return None
    return record if isinstance(record, RaisingStep) else None


def _innermost_algorithm_name(exc: BaseException, *, default: str) -> str:
    """Return the class name of the innermost algorithm frame in `exc`'s traceback.

    The walk skips the first entry: the frame that caught `exc` (`Pipeline.run`), which is
    never an algorithm frame. That frame is still executing, and reading its `f_locals` would
    snapshot `exc` onto it, creating an `exc -> traceback -> frame -> exc` cycle that keeps the
    pipeline's intermediate values alive until a cyclic garbage collection.
    """

    name = default
    tb = exc.__traceback__.tb_next if exc.__traceback__ is not None else None
    while tb is not None:
        owner = tb.tb_frame.f_locals.get("self")
        # `type()` rather than `isinstance`: a proxy overriding `__class__` must not match.
        if issubclass(type(owner), Algorithm):
            name = type(owner).__name__
        tb = tb.tb_next
    return name
