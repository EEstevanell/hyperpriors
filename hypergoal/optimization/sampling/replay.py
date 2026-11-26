"""Record/replay wrapper for samplers.

`ReplaySampler` is used for:
- deterministic debugging (replay the same decisions),
- producing an evidence-friendly `SamplerTrace` for persistence.

Replay guarantees:
- deterministic within the same Python major/minor + platform,
- not guaranteed across different Python versions/implementations.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from dataclasses import dataclass
import math
import struct
from typing import TypeVar

from hypergoal.optimization.sampling.sampler import Sampler
from hypergoal.optimization.sampling.trace import (
    SamplerTrace,
    TraceEvent,
    default_choice_label,
    encode_trace_events,
)

T = TypeVar("T")


def _options_digest(options: Sequence[object]) -> str:
    h = hashlib.sha256()
    for opt in options:
        h.update(repr(opt).encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()


def _weights_digest(weights: Sequence[float]) -> str:
    h = hashlib.sha256()
    for w in weights:
        wf = float(w)
        if not math.isfinite(wf):
            raise ValueError("weights must be finite.")
        h.update(struct.pack("!d", wf))
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class _HistoryEvent:
    method: str
    args_sig: str
    kwargs_sig: str
    result: object
    trace: TraceEvent | None = None


@dataclass(slots=True)
class _ReplayState:
    mode: str
    history: list[_HistoryEvent]
    cursor: int
    events: list[TraceEvent]


class ReplaySampler:
    """Wraps a sampler, recording calls and optionally replaying them strictly."""

    RECORD = "record"
    REPLAY = "replay"

    def __init__(self, sampler: Sampler, *, _state: _ReplayState | None = None) -> None:
        self._sampler = sampler
        self._state = (
            _ReplayState(mode=ReplaySampler.RECORD, history=[], cursor=0, events=[])
            if _state is None
            else _state
        )

    @property
    def sampler(self) -> Sampler:
        return self._sampler

    def replay(self) -> "ReplaySampler":
        """Switch to replay mode and rewind to the beginning."""

        self._state.mode = ReplaySampler.REPLAY
        self._state.cursor = 0
        self._state.events = []
        return self

    def to_trace(self) -> SamplerTrace:
        """Export the recorded sampling decisions as a JSON-serializable trace."""

        return encode_trace_events(list(self._state.events))

    def _next_expected(self) -> _HistoryEvent:
        if self._state.cursor >= len(self._state.history):
            raise TypeError(
                "Invalid invocation: replay history exhausted. "
                "Maybe you forgot to record (or called replay twice)?"
            )
        ev = self._state.history[self._state.cursor]
        self._state.cursor += 1
        return ev

    def _record_call(
        self,
        *,
        method: str,
        args_sig: str,
        kwargs_sig: str,
        result: T,
        trace: TraceEvent | None,
    ) -> T:
        if trace is not None:
            self._state.events.append(trace)
        self._state.history.append(
            _HistoryEvent(
                method=method,
                args_sig=args_sig,
                kwargs_sig=kwargs_sig,
                result=result,
                trace=trace,
            )
        )
        return result

    def _run_simple(self, method: str, *args: object, **kwargs: object) -> object:
        """Run a sampler method with strict record/replay semantics.

        This is used for methods where we can log the returned value directly.
        """

        args_sig = repr(args)
        kwargs_sig = repr(kwargs)
        if self._state.mode == ReplaySampler.RECORD:
            result = getattr(self._sampler, method)(*args, **kwargs)
            handle = kwargs.get("handle")
            trace: TraceEvent | None = None
            if method in {"discrete", "continuous", "boolean"}:
                trace = TraceEvent(
                    method=method,
                    handle="" if handle is None else str(handle),
                    value=(
                        result
                        if isinstance(result, bool)
                        else float(result) if method == "continuous" else int(result)
                    ),
                )
            return self._record_call(
                method=method,
                args_sig=args_sig,
                kwargs_sig=kwargs_sig,
                result=result,
                trace=trace,
            )

        expected = self._next_expected()
        if expected.method != method:
            raise TypeError(
                f"Invalid invocation of `{method}`, replay history says `{expected.method}` comes next."
            )
        if expected.args_sig != args_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with args={args_sig}, "
                f"replay history says args={expected.args_sig}."
            )
        if expected.kwargs_sig != kwargs_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with kwargs={kwargs_sig}, "
                f"replay history says kwargs={expected.kwargs_sig}."
            )
        if expected.trace is not None:
            self._state.events.append(expected.trace)
        return expected.result

    def choice(self, options: list[T] | tuple[T, ...], handle: str | None = None) -> T:
        return self._categorical_like("choice", options, handle=handle)

    def categorical(
        self, options: list[T] | tuple[T, ...], handle: str | None = None
    ) -> T:
        return self._categorical_like("categorical", options, handle=handle)

    def weighted_choice(
        self,
        options: list[T] | tuple[T, ...],
        *,
        weights: Sequence[float],
        handle: str | None = None,
    ) -> T:
        return self._weighted_categorical_like(
            "weighted_choice", options, weights=weights, handle=handle
        )

    def weighted_categorical(
        self,
        options: list[T] | tuple[T, ...],
        *,
        weights: Sequence[float],
        handle: str | None = None,
    ) -> T:
        return self._weighted_categorical_like(
            "weighted_categorical", options, weights=weights, handle=handle
        )

    def _categorical_like(
        self, method: str, options: list[T] | tuple[T, ...], *, handle: str | None
    ) -> T:
        args_sig = (
            f"(n_options={len(options)}, options_digest={_options_digest(options)})"
        )
        kwargs_sig = repr({"handle": handle})

        if self._state.mode == ReplaySampler.RECORD:
            idx = self._sampler._categorical_index(
                len(options), handle=handle
            )  # noqa: SLF001
            chosen = options[idx]
            label = default_choice_label(chosen)
            trace = TraceEvent(
                method=method,
                handle="" if handle is None else str(handle),
                value=int(idx),
                label=label,
            )
            return self._record_call(
                method=method,
                args_sig=args_sig,
                kwargs_sig=kwargs_sig,
                result=chosen,
                trace=trace,
            )

        expected = self._next_expected()
        if expected.method != method:
            raise TypeError(
                f"Invalid invocation of `{method}`, replay history says `{expected.method}` comes next."
            )
        if expected.args_sig != args_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with args={args_sig}, "
                f"replay history says args={expected.args_sig}."
            )
        if expected.kwargs_sig != kwargs_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with kwargs={kwargs_sig}, "
                f"replay history says kwargs={expected.kwargs_sig}."
            )
        if expected.trace is None:
            raise TypeError(
                f"Invalid invocation of `{method}`: replay history is missing a trace event."
            )
        self._state.events.append(expected.trace)
        idx = int(expected.trace.value)
        return options[idx]

    def _weighted_categorical_like(
        self,
        method: str,
        options: list[T] | tuple[T, ...],
        *,
        weights: Sequence[float],
        handle: str | None,
    ) -> T:
        if len(options) != len(weights):
            raise ValueError("options/weights length mismatch.")
        args_sig = (
            f"(n_options={len(options)}, options_digest={_options_digest(options)}, "
            f"weights_digest={_weights_digest(weights)})"
        )
        kwargs_sig = repr({"handle": handle})

        if self._state.mode == ReplaySampler.RECORD:
            idx = self._sampler._categorical_index_from_weights(  # noqa: SLF001
                weights, handle=handle
            )
            chosen = options[int(idx)]
            label = default_choice_label(chosen)
            trace = TraceEvent(
                method=method,
                handle="" if handle is None else str(handle),
                value=int(idx),
                label=label,
            )
            return self._record_call(
                method=method,
                args_sig=args_sig,
                kwargs_sig=kwargs_sig,
                result=chosen,
                trace=trace,
            )

        expected = self._next_expected()
        if expected.method != method:
            raise TypeError(
                f"Invalid invocation of `{method}`, replay history says `{expected.method}` comes next."
            )
        if expected.args_sig != args_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with args={args_sig}, "
                f"replay history says args={expected.args_sig}."
            )
        if expected.kwargs_sig != kwargs_sig:
            raise TypeError(
                f"Invalid invocation of `{method}` with kwargs={kwargs_sig}, "
                f"replay history says kwargs={expected.kwargs_sig}."
            )
        if expected.trace is None:
            raise TypeError(
                f"Invalid invocation of `{method}`: replay history is missing a trace event."
            )
        self._state.events.append(expected.trace)
        idx = int(expected.trace.value)
        return options[int(idx)]

    def with_ancestor(self, symbol: str) -> "ReplaySampler":
        """Return a child replay sampler with appended ancestor context.

        This preserves record/replay semantics by sharing history and trace state
        across all derived replay samplers.
        """

        args_sig = repr((symbol,))
        kwargs_sig = repr({})

        fn = getattr(self._sampler, "with_ancestor", None)
        if fn is None or not callable(fn):
            raise AttributeError(
                f"Underlying sampler does not support `with_ancestor`: {type(self._sampler)}"
            )

        if self._state.mode == ReplaySampler.RECORD:
            child_sampler = fn(symbol)
            if not isinstance(child_sampler, Sampler):
                raise TypeError(
                    "`with_ancestor` must return a `Sampler` instance; "
                    f"got {type(child_sampler)}."
                )
            self._state.history.append(
                _HistoryEvent(
                    method="with_ancestor",
                    args_sig=args_sig,
                    kwargs_sig=kwargs_sig,
                    result=None,
                    trace=None,
                )
            )
            return ReplaySampler(child_sampler, _state=self._state)

        expected = self._next_expected()
        if expected.method != "with_ancestor":
            raise TypeError(
                "Invalid invocation of `with_ancestor`, replay history says "
                f"`{expected.method}` comes next."
            )
        if expected.args_sig != args_sig:
            raise TypeError(
                f"Invalid invocation of `with_ancestor` with args={args_sig}, "
                f"replay history says args={expected.args_sig}."
            )
        if expected.kwargs_sig != kwargs_sig:
            raise TypeError(
                f"Invalid invocation of `with_ancestor` with kwargs={kwargs_sig}, "
                f"replay history says kwargs={expected.kwargs_sig}."
            )
        child_sampler = fn(symbol)
        if not isinstance(child_sampler, Sampler):
            raise TypeError(
                "`with_ancestor` must return a `Sampler` instance; "
                f"got {type(child_sampler)}."
            )
        return ReplaySampler(child_sampler, _state=self._state)

    def distribution(
        self, name: str, /, *, handle: str | None = None, **kwargs: object
    ) -> object:
        # Dispatch through the wrapper so decisions are traced.
        try:
            method = getattr(self, name)
        except AttributeError as e:
            raise ValueError(f"Unrecognized distribution name: {name!r}") from e
        return method(handle=handle, **kwargs)

    def discrete(self, min: int = 0, max: int = 10, handle: str | None = None) -> int:
        value = self._run_simple("discrete", min, max, handle=handle)
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        raise TypeError(
            f"Sampler returned non-int value for discrete distribution: {type(value)!r}."
        )

    def continuous(
        self, min: float = 0.0, max: float = 1.0, handle: str | None = None
    ) -> float:
        value = self._run_simple("continuous", min, max, handle=handle)
        if isinstance(value, bool):
            raise TypeError(
                "Sampler returned bool for continuous distribution; expected float."
            )
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeError(
            "Sampler returned non-numeric value for continuous distribution: "
            f"{type(value)!r}."
        )

    def boolean(self, handle: str | None = None) -> bool:
        return bool(self._run_simple("boolean", handle=handle))

    def __getattr__(self, attr: str) -> object:
        # Delegate other attributes to the underlying sampler (e.g., model access).
        return getattr(self._sampler, attr)
