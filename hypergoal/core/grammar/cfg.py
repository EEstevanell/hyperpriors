"""AutoGOAL-style Context-Free Grammar (CFG) generation for hyperparameters.

This module implements a small, XAutoLM-compatible CFG system:
- algorithms define hyperparameters via annotated `__init__` parameters,
- `generate_cfg(cls, registry=...)` builds a grammar that can instantiate `cls`,
- sampling uses a `SamplerLike` (core protocol) so core does not depend on optimization.

Compatibility goals:
- Preserve legacy handle naming conventions (e.g., `Class_param`) for warmstart compatibility.
- Preserve the `Union("Name", A, B, C)` pattern for inner algorithm choices.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, TypeVar, get_type_hints

from hypergoal.core.algorithms import Algorithm
from hypergoal.core.registry import get_registry
from hypergoal.core.grammar.sampler_protocol import SamplerLike, SupportsWithAncestor

T = TypeVar("T")


class Grammar:
    """Base grammar interface (legacy-compatible)."""

    def __init__(self, start: "Symbol") -> None:
        self._start = start

    def sample(
        self, *, max_iterations: int = 100, sampler: SamplerLike | None = None
    ) -> object:
        """Sample from this grammar starting at the start symbol."""

        if sampler is None:
            raise ValueError("sampler must be provided for core grammar sampling.")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be >= 1.")
        return self._sample(
            symbol=self._start, max_iterations=max_iterations, sampler=sampler
        )

    def __call__(self, sampler: SamplerLike | None = None) -> object:
        return self.sample(sampler=sampler)

    def _sample(
        self, *, symbol: "Symbol", max_iterations: int, sampler: SamplerLike
    ) -> object:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class Symbol:
    """A named non-terminal."""

    name: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Symbol.name must not be empty.")

    def __repr__(self) -> str:  # pragma: no cover - readability only
        return f"Symbol(name={self.name!r})"


class Production(Protocol):
    """A grammar production for a head symbol."""

    @property
    def head(self) -> Symbol: ...

    def sample(
        self, sampler: SamplerLike, namespace: dict[str, object], max_iterations: int
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class Empty:
    head: Symbol
    grammar: "ContextFreeGrammar"

    def sample(
        self, sampler: SamplerLike, namespace: dict[str, object], max_iterations: int
    ) -> object:
        _ = sampler, namespace, max_iterations
        return None


@dataclass(frozen=True, slots=True)
class OneOf:
    head: Symbol
    grammar: "ContextFreeGrammar"
    options: tuple[Symbol, ...]

    def sample(
        self, sampler: SamplerLike, namespace: dict[str, object], max_iterations: int
    ) -> object:
        if max_iterations <= 0:
            raise ValueError("Max iterations exceeded while sampling CFG.")

        # Context propagation: parent symbol becomes an ancestor if supported.
        s: SamplerLike = sampler
        if isinstance(sampler, SupportsWithAncestor):
            s = sampler.with_ancestor(self.head.name)  # type: ignore[assignment]

        option = s.choice(list(self.options), handle=self.head.name)
        return self.grammar[option].sample(s, namespace, max_iterations - 1)


@dataclass(frozen=True, slots=True)
class Callable:
    head: Symbol
    grammar: "ContextFreeGrammar"
    name: str
    parameters: dict[str, Symbol | object]

    def sample(
        self, sampler: SamplerLike, namespace: dict[str, object], max_iterations: int
    ) -> object:
        if max_iterations <= 0:
            raise ValueError("Max iterations exceeded while sampling CFG.")

        # Context propagation: parent symbol becomes an ancestor if supported.
        s: SamplerLike = sampler
        if isinstance(sampler, SupportsWithAncestor):
            s = sampler.with_ancestor(self.head.name)  # type: ignore[assignment]

        kwargs: dict[str, object] = {}
        for arg, sym in self.parameters.items():
            if isinstance(sym, Symbol):
                kwargs[arg] = self.grammar[sym].sample(s, namespace, max_iterations - 1)
            else:
                kwargs[arg] = sym

        fn = namespace.get(self.name)
        if fn is None or not callable(fn):
            raise TypeError(f"CFG namespace missing callable {self.name!r}.")
        obj = fn(**kwargs)

        # Legacy hook: if the created object has a `sample(...)` method, let it refine itself.
        sample_hook = getattr(obj, "sample", None)
        if callable(sample_hook):
            sample_hook(s, max_iterations=max_iterations)

        return obj


@dataclass(frozen=True, slots=True)
class Distribution(Callable):
    def sample(
        self, sampler: SamplerLike, namespace: dict[str, object], max_iterations: int
    ) -> object:
        _ = namespace, max_iterations
        # Do NOT push `head` as an ancestor here: ancestors are meant to capture the *parent*
        # derivation context. The `head` symbol is already used as the stable handle.
        return sampler.distribution(self.name, handle=self.head.name, **self.parameters)  # type: ignore[arg-type]


class ContextFreeGrammar(Grammar):
    """A minimal CFG implementation."""

    def __init__(
        self, *, start: Symbol, namespace: dict[str, object] | None = None
    ) -> None:
        super().__init__(start)
        self._namespace = {} if namespace is None else dict(namespace)
        self._productions: dict[Symbol, Production] = {}

    @property
    def namespace(self) -> dict[str, object]:
        return self._namespace

    def add(self, symbol: Symbol, production: Production) -> None:
        if symbol in self._productions:
            raise ValueError("Symbol is already defined; call replace(...) instead.")
        self._productions[symbol] = production

    def replace(self, symbol: Symbol, production: Production) -> None:
        if symbol not in self._productions:
            raise ValueError("Symbol is not defined; call add(...) instead.")
        self._productions[symbol] = production

    def __contains__(self, symbol: Symbol) -> bool:
        return symbol in self._productions

    def __getitem__(self, symbol: Symbol) -> Production:
        return self._productions[symbol]

    def productions_by_name(self) -> dict[str, Production]:
        """Return productions keyed by head symbol name.

        This is intended for observability/introspection tooling (for example, building
        bounded action surfaces for Hyperpriors). Sampling does not require it.
        """

        return {
            symbol.name: production for symbol, production in self._productions.items()
        }

    def _sample(
        self, *, symbol: Symbol, max_iterations: int, sampler: SamplerLike
    ) -> object:
        production = self._productions[symbol]
        return production.sample(sampler, self._namespace, max_iterations)


class SupportsGenerateCfg(Protocol):
    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar: ...


def generate_cfg(
    cls: object, *, registry: list[type] | None = None
) -> ContextFreeGrammar:
    """Generate a CFG from an annotated class or function.

    Args:
        cls: A class (preferred) or callable with annotated arguments.
        registry: Optional list of classes pre-registered in the grammar namespace. This is
            required for resolving string annotations that refer to other algorithms.

    Returns:
        A `ContextFreeGrammar` whose start symbol instantiates `cls`.
    """

    return _generate_cfg(cls, registry=registry)


def _generate_cfg(
    cls: object,
    *,
    grammar: ContextFreeGrammar | None = None,
    head: Symbol | None = None,
    registry: list[type] | None = None,
) -> ContextFreeGrammar:
    symbol = head or Symbol(getattr(cls, "__name__", type(cls).__name__))

    if grammar is None:
        grammar = ContextFreeGrammar(start=symbol)
        if registry is not None:
            for c in registry:
                grammar.namespace[getattr(c, "__name__", repr(c))] = c
    elif symbol in grammar:
        return grammar

    grammar.namespace[symbol.name] = cls

    gen = getattr(cls, "generate_cfg", None)
    if callable(gen):
        generated = gen(grammar, symbol)
        if not isinstance(generated, ContextFreeGrammar):
            raise TypeError(
                "generate_cfg must return ContextFreeGrammar "
                f"(got {type(generated)!r})."
            )
        return generated

    grammar.add(symbol, Empty(symbol, grammar))

    if inspect.isclass(cls):
        signature = inspect.signature(getattr(cls, "__init__"))
        fn = getattr(cls, "__init__")
    elif callable(cls):
        signature = inspect.signature(cls)
        fn = cls
    else:
        raise TypeError(f"Unable to obtain signature for {cls!r}.")

    # Resolve postponed annotations (PEP 563) and strings.
    try:
        hints = get_type_hints(  # type: ignore[arg-type]
            fn,
            globalns=getattr(fn, "__globals__", {}),
            localns=(
                dict(getattr(cls, "__dict__", {})) if inspect.isclass(cls) else None
            ),
        )
    except Exception:
        hints = {}

    parameters: dict[str, Symbol | object] = {}
    has_gated_selector = False
    for param_name, param_obj in signature.parameters.items():
        if param_name in {"self", "args", "kwargs"}:
            continue
        if param_obj.kind in {param_obj.VAR_POSITIONAL, param_obj.VAR_KEYWORD}:
            continue

        annotation = hints.get(param_name, param_obj.annotation)
        if annotation is inspect.Parameter.empty:
            if param_obj.default is inspect.Parameter.empty:
                raise TypeError(
                    f"In <{symbol.name}>: missing type annotation for parameter {param_name!r}."
                )
            # Unannotated params with defaults are treated as constants (not in grammar).
            continue

        # Special-case recursion marker.
        if annotation == "self":
            annotation = cls

        if isinstance(annotation, str):
            # Prefer the grammar namespace for simple forward refs, but support postponed
            # evaluation expressions (e.g., `"DiscreteValue(1, 3)"`) as a fallback.
            if annotation in grammar.namespace:
                annotation = grammar.namespace[annotation]
            else:
                globalns = getattr(fn, "__globals__", {})
                localns = (
                    dict(getattr(cls, "__dict__", {})) if inspect.isclass(cls) else {}
                )
                try:
                    annotation = eval(annotation, globalns, localns)
                except Exception as e:
                    raise ValueError(
                        "String annotation could not be resolved for CFG generation: "
                        f"{annotation!r}."
                    ) from e

        if (
            isinstance(annotation, AlgorithmSelection)
            and annotation.active_when is not None
        ):
            has_gated_selector = True

        if hasattr(annotation, "__name__"):
            param_symbol = Symbol(getattr(annotation, "__name__"))  # type: ignore[arg-type]
        else:
            # Legacy stable symbol naming for values/hyperparams.
            param_symbol = Symbol(f"{symbol.name}_{param_name}")

        _generate_cfg(annotation, grammar=grammar, head=param_symbol, registry=registry)
        parameters[param_name] = param_symbol

    if has_gated_selector and inspect.isclass(cls):
        # Fail at search-space build time on a gate that names no boolean parameter.
        selector_gates(cls)

    grammar.replace(
        symbol,
        Callable(
            head=symbol,
            grammar=grammar,
            name=symbol.name,
            parameters=parameters,
        ),
    )
    return grammar


# ---- Legacy annotation helpers ----


@dataclass(frozen=True, slots=True)
class DiscreteValue:
    """Discrete integer hyperparameter on [min, max] (inclusive)."""

    min: int
    max: int

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        grammar.add(
            head,
            Distribution(
                head=head,
                grammar=grammar,
                name="discrete",
                parameters={"min": int(self.min), "max": int(self.max)},
            ),
        )
        return grammar


@dataclass(frozen=True, slots=True)
class ContinuousValue:
    """Continuous float hyperparameter on [min, max]."""

    min: float
    max: float

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        grammar.add(
            head,
            Distribution(
                head=head,
                grammar=grammar,
                name="continuous",
                parameters={"min": float(self.min), "max": float(self.max)},
            ),
        )
        return grammar


@dataclass(frozen=True, slots=True)
class CategoricalValue:
    """Categorical hyperparameter with a finite list of options."""

    options: tuple[object, ...]

    def __init__(self, *options: object) -> None:
        object.__setattr__(self, "options", tuple(options))

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        grammar.add(
            head,
            Distribution(
                head=head,
                grammar=grammar,
                name="categorical",
                parameters={"options": list(self.options)},
            ),
        )
        return grammar


@dataclass(frozen=True, slots=True)
class BooleanValue:
    """Boolean hyperparameter."""

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        grammar.add(
            head,
            Distribution(head=head, grammar=grammar, name="boolean", parameters={}),
        )
        return grammar


class Union:
    """Legacy inner-algorithm choice helper: `Union('Name', A, B, C)`."""

    __slots__ = ("__name__", "clss")

    __name__: str
    clss: tuple[type, ...]

    def __init__(self, name: str, *clss: type) -> None:
        if not name:
            raise ValueError("Union name must not be empty.")
        if not clss:
            raise ValueError("Union must include at least one class.")
        self.__name__ = str(name)
        self.clss = tuple(clss)

    def __repr__(self) -> str:  # pragma: no cover - readability only
        return self.__name__

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        symbol = head or Symbol(self.__name__)
        if symbol in grammar:
            return grammar

        grammar.add(symbol, Empty(symbol, grammar))
        children: list[Symbol] = []
        for child in self.clss:
            child_symbol = Symbol(getattr(child, "__name__", repr(child)))
            children.append(child_symbol)
            _generate_cfg(child, grammar=grammar, head=child_symbol, registry=None)

        grammar.replace(
            symbol,
            OneOf(
                head=symbol,
                grammar=grammar,
                options=tuple(children),
            ),
        )
        return grammar


@dataclass(frozen=True, slots=True)
class AlgorithmSelection:
    """Legacy-style dynamic algorithm selector for constructor parameters.

    Use via the `select_algorithm(...)` helper in class annotations:

        inner: select_algorithm(
            InputType,
            OutputType,
            include=[...],
            exceptions=[...],
            include_tags=[...],
            exclude_tags=[...],
            active_when="use_inner",
        )

    `active_when` names a `BooleanValue` constructor parameter of the same class; the
    selected component is used only when that flag is true. It is metadata only and does
    not affect sampling, so the component is still drawn when the flag is false.
    """

    inputs: tuple[type, ...]
    output: type
    include: tuple[str, ...] | None = None
    exceptions: tuple[str, ...] | None = None
    include_tags: tuple[str, ...] | None = None
    exclude_tags: tuple[str, ...] | None = None
    active_when: str | None = None

    def _matches_includes(self, cls: type[Algorithm]) -> bool:
        if self.include is None:
            return True
        haystack_name = cls.__name__.lower()
        haystack_module = cls.__module__.lower()
        return any(
            needle in haystack_name or needle in haystack_module
            for needle in self.include
        )

    def _matches_exceptions(self, cls: type[Algorithm]) -> bool:
        if self.exceptions is None:
            return True
        haystack_name = cls.__name__.lower()
        haystack_module = cls.__module__.lower()
        return not any(
            needle in haystack_name or needle in haystack_module
            for needle in self.exceptions
        )

    def _matches_tag_filters(self, cls: type[Algorithm]) -> bool:
        registry = get_registry()
        entry = registry.get(cls.__name__)
        tags = {tag.lower() for tag in entry.tags} if entry is not None else set()

        if self.include_tags is not None and tags.isdisjoint(self.include_tags):
            return False
        if self.exclude_tags is not None and not tags.isdisjoint(self.exclude_tags):
            return False
        return True

    def _is_compatible(self, candidate: object) -> bool:
        if not inspect.isclass(candidate):
            return False
        if not issubclass(candidate, Algorithm):
            return False
        if not self._matches_includes(candidate):
            return False
        if not self._matches_exceptions(candidate):
            return False
        if not self._matches_tag_filters(candidate):
            return False

        try:
            input_types = candidate.input_types()
            output_type = candidate.output_type()
        except Exception:
            return False

        if len(input_types) != len(self.inputs):
            return False

        for expected, real in zip(self.inputs, input_types, strict=True):
            if not issubclass(expected, real):
                return False

        if not issubclass(output_type, self.output):
            return False

        return True

    def generate_cfg(
        self, grammar: ContextFreeGrammar, head: Symbol
    ) -> ContextFreeGrammar:
        compatible = [
            candidate
            for candidate in grammar.namespace.values()
            if self._is_compatible(candidate)
        ]

        if not compatible:
            raise ValueError(
                "Cannot find compatible algorithm for selector "
                f"(inputs={self.inputs}, output={self.output}, "
                f"include={self.include}, exceptions={self.exceptions}, "
                f"include_tags={self.include_tags}, exclude_tags={self.exclude_tags})."
            )

        ordered = tuple(
            sorted(
                set(compatible),
                key=lambda cls: (
                    cls.__module__,
                    cls.__qualname__,
                    cls.__name__,
                ),
            )
        )
        return Union(head.name, *ordered).generate_cfg(grammar, head)


def select_algorithm(
    *annotations: type,
    include: list[str] | None = None,
    exceptions: list[str] | None = None,
    include_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    active_when: str | None = None,
) -> AlgorithmSelection:
    """Create a dynamic algorithm selector annotation.

    Args:
        *annotations: Input types followed by output type.
        include: Optional substring filters (class/module) to include.
        exceptions: Optional substring filters (class/module) to exclude.
        include_tags: Optional registry-tag filters to include.
        exclude_tags: Optional registry-tag filters to exclude.
        active_when: Optional name of the owning class's `BooleanValue` parameter that
            gates whether the selected component is used (see `selector_gates`).
    """

    if len(annotations) < 2:
        raise ValueError(
            "select_algorithm(...) expects at least one input type and one output type."
        )
    if active_when is not None and not active_when.isidentifier():
        raise ValueError(
            "select_algorithm(active_when=...) must name a constructor parameter "
            f"(got {active_when!r})."
        )

    *inputs, output = annotations
    include_norm = (
        tuple(token.strip().lower() for token in include if token.strip())
        if include is not None
        else None
    )
    exceptions_norm = (
        tuple(token.strip().lower() for token in exceptions if token.strip())
        if exceptions is not None
        else None
    )
    include_tags_norm = (
        tuple(token.strip().lower() for token in include_tags if token.strip())
        if include_tags is not None
        else None
    )
    exclude_tags_norm = (
        tuple(token.strip().lower() for token in exclude_tags if token.strip())
        if exclude_tags is not None
        else None
    )
    return AlgorithmSelection(
        inputs=tuple(inputs),
        output=output,
        include=include_norm,
        exceptions=exceptions_norm,
        include_tags=include_tags_norm,
        exclude_tags=exclude_tags_norm,
        active_when=active_when,
    )


@functools.cache
def selector_gates(cls: type) -> Mapping[str, str]:
    """Return `{selector parameter: boolean gate parameter}` declared on `cls.__init__`.

    Only selectors declared with `select_algorithm(..., active_when=...)` appear. Raises
    `TypeError` when the annotations cannot be resolved or a gate does not name a
    `BooleanValue` constructor parameter.
    """

    fn = cls.__init__
    try:
        hints = get_type_hints(
            fn,
            globalns=getattr(fn, "__globals__", {}),
            localns=dict(vars(cls)),
        )
    except Exception as e:
        raise TypeError(
            f"Cannot resolve {cls.__name__}.__init__ annotations to read selector gates."
        ) from e

    gates = {
        name: annotation.active_when
        for name, annotation in hints.items()
        if isinstance(annotation, AlgorithmSelection)
        and annotation.active_when is not None
    }
    for selector, gate in gates.items():
        if not isinstance(hints.get(gate), BooleanValue):
            raise TypeError(
                f"{cls.__name__}.{selector} is gated by {gate!r}, which is not a "
                "BooleanValue constructor parameter."
            )
    return MappingProxyType(gates)
