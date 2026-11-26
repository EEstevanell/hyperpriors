"""Semantic type system.

This module is intentionally a small, mostly self-contained port of the XAutoLM/AutoGOAL
semantic types implementation (AutoGOAL's `kb/_semantics.py`).

Key HyperGOAL deviation:
- `Target[T]` replaces legacy `Supervised[T]` and is NOT a semantic subtype of `T`.
  It is a role wrapper to keep ground-truth targets distinct from predictions.
"""

from __future__ import annotations

import copyreg
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Callable, ClassVar, NoReturn, Type, TypeAlias, TypeVar, cast

TSType = TypeVar("TSType", bound="SemanticType")


ReduceResult: TypeAlias = (
    str
    | tuple[Callable[..., "SemanticTypeMeta"], tuple[object, ...]]
    | tuple[Callable[..., "SemanticTypeMeta"], tuple[object, ...], object | None]
)


@dataclass(frozen=True, slots=True)
class SemanticRef:
    """Canonical semantic type descriptor used for serialization/interning."""

    kind: str
    args: tuple[object, ...] = ()


class SemanticTypeMeta(type):
    """Metaclass enabling semantic isinstance/issubclass checks and specialization."""

    def __instancecheck__(cls, instance: object) -> bool:  # noqa: D401
        # `isinstance(x, MySemanticType)` delegates to `_match`.
        return cast(type[SemanticType], cls)._match(instance)

    def __getitem__(cls, args: object) -> type["SemanticType"]:
        # Enables `Seq[T]` and `Tensor[d, data, structure]` syntax.
        if isinstance(args, tuple):
            return cast(type[SemanticType], cls)._specialize(*args)
        return cast(type[SemanticType], cls)._specialize(args)

    def __subclasscheck__(cls, subclass: type) -> bool:  # noqa: D401
        # `issubclass(A, B)` asks B's metaclass whether A semantically conforms to B.
        if hasattr(subclass, "_conforms") and subclass._conforms(cls):
            return True
        return super().__subclasscheck__(subclass)

    def __call__(self, *args: object, **kwargs: object) -> NoReturn:
        raise TypeError("Cannot instantiate a semantic type")

    def __repr__(cls) -> str:
        return cast(type[SemanticType], cls)._name()


class SemanticType(metaclass=SemanticTypeMeta):
    """Base class for all semantic types.

    Semantic types are never instantiated; they are used for annotations and semantic matching.
    """

    @classmethod
    def _match(cls, x: object) -> bool:
        return False

    @classmethod
    def validate(
        cls, value: object, *, sample_k: int = 32
    ) -> "ValidationMismatch | None":
        """Best-effort validation for a concrete value against this semantic type.

        This hook is intended for API-time checks (e.g., `AutoML.fit(...)`). It is bounded and
        deterministic by default to avoid O(n) full scans on large datasets.

        Default behavior delegates to `isinstance(value, cls)` (i.e., `_match`).

        Args:
            value: Concrete value (often a column/batch object).
            sample_k: Max number of elements to sample for sequence-like representations.

        Returns:
            A `ValidationMismatch` if an obvious mismatch is detected, otherwise `None`.

        Raises:
            ValueError: If `sample_k <= 0`.
        """

        if sample_k <= 0:
            raise ValueError(f"sample_k must be >= 1 (got {sample_k}).")

        if isinstance(value, cls):
            return None
        return ValidationMismatch(index=0, observed=value)

    @classmethod
    def _conforms(cls, other: type) -> bool:
        return False

    @classmethod
    def _name(cls) -> str:
        return cls.__name__

    @classmethod
    def _specialize(cls, *args: object) -> type["SemanticType"]:
        raise TypeError(f"{cls} cannot be specialized")

    @classmethod
    def __class_getitem__(cls, args: object) -> type["SemanticType"]:
        # Type checkers primarily look for `__class_getitem__` to support `T[...]`.
        if isinstance(args, tuple):
            return cls._specialize(*args)
        return cls._specialize(args)

    @classmethod
    def _reduce(cls) -> ReduceResult:
        # Returning a global name is enough for module-level (non-specialized) types.
        return cls._name()

    @staticmethod
    def infer(x: object) -> type["SemanticType"]:
        """Infer the most specific SemanticType matching `x`.

        Notes:
        - This inspects classes defined in this module (kept self-contained on purpose).
        - It is deterministic because `inspect.getmembers` is name-sorted.
        """
        types = inspect.getmembers(inspect.getmodule(SemanticType), inspect.isclass)
        best_type: type[SemanticType] = SemanticType

        for _, t in types:
            if not issubclass(t, SemanticType):
                continue
            if isinstance(x, t) and issubclass(t, best_type):
                best_type = t

        if best_type is SemanticType:
            raise ValueError(f"Cannot infer semantic type for {x!r}")

        return best_type


def _declares_specialization_marker(cls: type, marker: str) -> bool:
    return marker in getattr(cls, "__dict__", {})


def _reduce_semantic_type(t: SemanticTypeMeta) -> ReduceResult:
    semantic_type = cast(type[SemanticType], t)
    return (_resolve_semantic_ref, (_semantic_type_ref(semantic_type),))


def _semantic_type_ref(t: type[SemanticType]) -> SemanticRef:
    if issubclass(t, Seq) and t is not Seq and hasattr(t, "__internal_type__"):
        internal = cast(type[SemanticType], t.__internal_type__)
        return SemanticRef(kind="seq", args=(_semantic_type_ref(internal),))

    if issubclass(t, Target) and t is not Target and hasattr(t, "__internal_type__"):
        internal = cast(type[SemanticType], t.__internal_type__)
        return SemanticRef(kind="target", args=(_semantic_type_ref(internal),))

    if issubclass(t, Tensor) and t is not Tensor and hasattr(t, "_flags"):
        flags_fn = getattr(t, "_flags", None)
        if not callable(flags_fn):
            raise TypeError(
                f"Invalid Tensor specialization without callable _flags: {t!r}."
            )
        dim, internal, structure = cast(
            tuple[int | None, TensorData | None, TensorStructure | None],
            flags_fn(),
        )
        internal_name = None if internal is None else internal.name
        structure_name = None if structure is None else structure.name
        return SemanticRef(
            kind="tensor",
            args=(dim, internal_name, structure_name),
        )

    return SemanticRef(kind="leaf", args=(t.__module__, t.__qualname__))


def _resolve_semantic_ref(ref: SemanticRef) -> SemanticTypeMeta:
    if ref.kind == "leaf":
        if len(ref.args) != 2:
            raise TypeError(f"Invalid leaf semantic ref args: {ref.args!r}.")
        module_name, qualname = ref.args
        if not isinstance(module_name, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid leaf semantic ref payload: {ref.args!r}.")
        return cast(
            SemanticTypeMeta,
            _resolve_leaf_semantic_type(module_name=module_name, qualname=qualname),
        )

    if ref.kind == "seq":
        if len(ref.args) != 1 or not isinstance(ref.args[0], SemanticRef):
            raise TypeError(f"Invalid seq semantic ref args: {ref.args!r}.")
        internal = cast(type[SemanticType], _resolve_semantic_ref(ref.args[0]))
        return cast(SemanticTypeMeta, Seq._specialize(internal))

    if ref.kind == "target":
        if len(ref.args) != 1 or not isinstance(ref.args[0], SemanticRef):
            raise TypeError(f"Invalid target semantic ref args: {ref.args!r}.")
        internal = cast(type[SemanticType], _resolve_semantic_ref(ref.args[0]))
        return cast(SemanticTypeMeta, Target._specialize(internal))

    if ref.kind == "tensor":
        if len(ref.args) != 3:
            raise TypeError(f"Invalid tensor semantic ref args: {ref.args!r}.")
        dimension, internal_name, structure_name = ref.args
        if dimension is not None and not isinstance(dimension, int):
            raise TypeError(f"Invalid tensor dimension in semantic ref: {dimension!r}.")
        if internal_name is not None and not isinstance(internal_name, str):
            raise TypeError(
                f"Invalid tensor internal name in semantic ref: {internal_name!r}."
            )
        if structure_name is not None and not isinstance(structure_name, str):
            raise TypeError(
                "Invalid tensor structure name in semantic ref: " f"{structure_name!r}."
            )
        internal = _resolve_tensor_data_name(internal_name)
        structure = _resolve_tensor_structure_name(structure_name)
        return cast(
            SemanticTypeMeta, Tensor._specialize(dimension, internal, structure)
        )

    raise TypeError(f"Unknown semantic ref kind: {ref.kind!r}.")


def _resolve_leaf_semantic_type(
    *, module_name: str, qualname: str
) -> type[SemanticType]:
    module = import_module(module_name)
    target: object = module
    for attr in qualname.split("."):
        target = getattr(target, attr)
    if not isinstance(target, type) or not issubclass(target, SemanticType):
        raise TypeError(
            f"Resolved leaf semantic ref is not a SemanticType subclass: {target!r}."
        )
    return cast(type[SemanticType], target)


def _resolve_tensor_data_name(name: str | None) -> TensorData | None:
    if name is None:
        return None
    data_by_name: dict[str, TensorData] = {
        Categorical.name: Categorical,
        Continuous.name: Continuous,
        Discrete.name: Discrete,
    }
    try:
        return data_by_name[name]
    except KeyError as e:
        raise TypeError(f"Unknown TensorData name in semantic ref: {name!r}.") from e


def _resolve_tensor_structure_name(name: str | None) -> TensorStructure | None:
    if name is None:
        return None
    structure_by_name: dict[str, TensorStructure] = {
        Dense.name: Dense,
        Sparse.name: Sparse,
    }
    try:
        return structure_by_name[name]
    except KeyError as e:
        raise TypeError(
            f"Unknown TensorStructure name in semantic ref: {name!r}."
        ) from e


def _canonicalize_semantic_type(t: type[SemanticType]) -> type[SemanticType]:
    try:
        return cast(type[SemanticType], _resolve_semantic_ref(_semantic_type_ref(t)))
    except (AttributeError, ModuleNotFoundError, TypeError):
        # Local/non-importable semantic classes (e.g., test-scoped definitions) cannot be
        # canonicalized through module+qualname lookup; preserve original identity in-process.
        return t


copyreg.pickle(SemanticTypeMeta, _reduce_semantic_type)


# --- Text hierarchy (minimal) ---


class Text(SemanticType):
    @classmethod
    def _match(cls, x: object) -> bool:
        return isinstance(x, str)


class GeneratedText(Text):
    pass


class Prompt(Text):
    pass


class Document(Text):
    pass


class Sentence(Document):
    @classmethod
    def _match(cls, x: object) -> bool:
        return super()._match(x) and x.count(".") <= 1  # type: ignore[union-attr]


class Word(Sentence):
    @classmethod
    def _match(cls, x: object) -> bool:
        return super()._match(x) and " " not in x  # type: ignore[union-attr]


class Token(Word):
    """Atomic lexical token extracted from text."""

    @classmethod
    def _match(cls, x: object) -> bool:
        """Return False: tokens are not safely inferable from raw strings.

        Tokens/normalized tokens are typically produced by a tokenizer and represented as plain
        strings. At runtime, a raw string value is indistinguishable from a token without extra
        structure/metadata. We therefore avoid matching to keep `SemanticType.infer(...)`
        deterministic (e.g., infer("hello") -> Word).
        """

        _ = x
        return False


class NormalizedToken(Token):
    """Token after normalization/cleanup transformations."""


class Stem(SemanticType):
    """Morphological root/token stem represented as text.

    Stems are output semantics, not a robust runtime discriminator.
    """

    @classmethod
    def _match(cls, x: object) -> bool:
        _ = x
        return False


class Synset(Text):
    """WordNet synset identifier (commonly ``lemma.pos.nn``)."""

    @classmethod
    def _match(cls, x: object) -> bool:
        if not isinstance(x, str) or " " in x:
            return False
        parts = x.split(".")
        if len(parts) != 3:
            return False
        return bool(parts[0]) and bool(parts[1]) and parts[2].isdigit()


class Postag(SemanticType):
    """Part-of-speech tagged token represented as ``(word, tag)``."""

    @classmethod
    def _match(cls, x: object) -> bool:
        if not isinstance(x, tuple) or len(x) != 2:
            return False
        word, tag = x
        return isinstance(word, str) and isinstance(tag, str)


class Chunktag(SemanticType):
    """Chunk-tagged token represented as ``((word, pos), chunk_tag)``."""

    @classmethod
    def _match(cls, x: object) -> bool:
        if not isinstance(x, tuple) or len(x) != 2:
            return False
        token, chunk = x
        return isinstance(token, Postag) and isinstance(chunk, str)


class Sentiment(SemanticType):
    """Sentiment score mapping, e.g. ``{\"positive\": 0.7, \"negative\": 0.2}``."""

    @classmethod
    def _match(cls, x: object) -> bool:
        if not isinstance(x, dict):
            return False
        if not x:
            return True
        return all(
            isinstance(key, str) and isinstance(value, (int, float))
            for key, value in x.items()
        )


class FeatureSet(SemanticType):
    """Feature mapping for token/classification pipelines."""

    @classmethod
    def _match(cls, x: object) -> bool:
        if not isinstance(x, dict):
            return False
        return all(isinstance(key, str) for key in x)


# --- Generic wrappers (Seq[T], Target[T]) ---


def _specialize_seq(internal_type: Type[SemanticType]) -> SemanticTypeMeta:
    return cast(SemanticTypeMeta, Seq._specialize(internal_type))


class Seq(SemanticType):
    """Represents a sequence (list/tuple) of an internal semantic type."""

    __internal_types: dict[SemanticRef, type[SemanticType]] = {}
    __internal_type__: ClassVar[type[SemanticType]]

    @classmethod
    def _specialize(cls, *args: object) -> type[SemanticType]:
        if len(args) != 1:
            raise TypeError("Seq[...] expects exactly one argument.")
        internal_type = args[0]
        if not isinstance(internal_type, type) or not issubclass(
            internal_type, SemanticType
        ):
            raise TypeError("Seq[...] internal type must be a SemanticType.")

        internal_type = _canonicalize_semantic_type(
            cast(type[SemanticType], internal_type)
        )
        key = _semantic_type_ref(internal_type)

        try:
            return Seq.__internal_types[key]
        except KeyError:
            pass

        class SeqImp(Seq):
            __internal_type__: ClassVar[type[SemanticType]] = internal_type

            @classmethod
            def _name(cls) -> str:
                return f"Seq[{internal_type}]"

            @classmethod
            def _match(cls, x: object) -> bool:
                if not isinstance(x, (list, tuple)):
                    return False
                if len(x) == 0:
                    return True
                return all(isinstance(elem, internal_type) for elem in x)

            @classmethod
            def validate(
                cls, value: object, *, sample_k: int = 32
            ) -> "ValidationMismatch | None":
                if sample_k <= 0:
                    raise ValueError(f"sample_k must be >= 1 (got {sample_k}).")

                if not _is_sequence_like(value):
                    return ValidationMismatch(index=0, observed=value)

                seq = cast(Sequence[object], value)
                n = len(seq)
                if n == 0:
                    return None

                for i in _sample_indices(n, sample_k):
                    elem = seq[i]
                    mismatch = internal_type.validate(elem, sample_k=sample_k)
                    if mismatch is not None:
                        return ValidationMismatch(index=i, observed=elem)
                return None

            @classmethod
            def _specialize(cls, *args: object, **kwargs: object):
                raise TypeError("Cannot further specialize a `Seq` type.")

            @classmethod
            def _conforms(cls, other: type) -> bool:
                if not issubclass(other, Seq):
                    return False
                if other is Seq:
                    return True
                if not _declares_specialization_marker(other, "__internal_type__"):
                    return False
                other_seq = cast(type[Seq], other)
                return issubclass(cls.__internal_type__, other_seq.__internal_type__)

            @classmethod
            def _reduce(cls):
                return (_specialize_seq, (internal_type,))

        Seq.__internal_types[key] = SeqImp
        return SeqImp


def _specialize_target(internal_type: Type[SemanticType]) -> SemanticTypeMeta:
    return cast(SemanticTypeMeta, Target._specialize(internal_type))


class Target(SemanticType):
    """Role wrapper for ground-truth targets.

    Important rule:
    - `Target[T]` is NOT a subtype of `T`.
    """

    __internal_types: dict[SemanticRef, type[SemanticType]] = {}
    __internal_type__: ClassVar[type[SemanticType]]

    @classmethod
    def _specialize(cls, *args: object) -> type[SemanticType]:
        if len(args) != 1:
            raise TypeError("Target[...] expects exactly one argument.")
        internal_type = args[0]
        if not isinstance(internal_type, type) or not issubclass(
            internal_type, SemanticType
        ):
            raise TypeError("Target[...] internal type must be a SemanticType.")

        internal_type = _canonicalize_semantic_type(
            cast(type[SemanticType], internal_type)
        )
        key = _semantic_type_ref(internal_type)

        try:
            return Target.__internal_types[key]
        except KeyError:
            pass

        class TargetImp(Target):
            __internal_type__: ClassVar[type[SemanticType]] = internal_type

            @classmethod
            def _name(cls) -> str:
                return f"Target[{cls.__internal_type__}]"

            @classmethod
            def _get_internal_type(cls) -> type[SemanticType]:
                return cls.__internal_type__

            @classmethod
            def _match(cls, x: object) -> bool:
                # Targets are role-typed. We do not structural-match values to Target[T].
                return False

            @classmethod
            def _conforms(cls, other: type) -> bool:
                if not issubclass(other, Target):
                    return False
                if other is Target:
                    return True
                if not _declares_specialization_marker(other, "__internal_type__"):
                    return False
                other_target = cast(type[Target], other)
                return issubclass(cls.__internal_type__, other_target.__internal_type__)

            @classmethod
            def _reduce(cls):
                return (_specialize_target, (internal_type,))

        Target.__internal_types[key] = TargetImp
        return TargetImp


# Compatibility alias: legacy name used by AutoGOAL/XAutoLM.
Supervised = Target


# --- Tensor types (optional numpy/scipy dependencies) ---

try:
    import numpy as _np
    from numpy import ndarray as _ndarray
except Exception:  # pragma: no cover - optional dependency
    _np = None
    _ndarray = None

try:
    from scipy.sparse import spmatrix as _spmatrix
except Exception:  # pragma: no cover - optional dependency
    _spmatrix = None


class TensorStructure:
    def __init__(self, base_class: type | None, name: str) -> None:
        self.base_class = base_class
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def match(self, x: object) -> bool:
        if self.base_class is None:
            return False
        return isinstance(x, self.base_class)

    def __eq__(self, o: object) -> bool:
        return isinstance(o, TensorStructure) and o.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)


Dense = TensorStructure(_ndarray, "Dense")
Sparse = TensorStructure(_spmatrix, "Sparse")


class TensorData:
    def __init__(self, dtype_label: str, name: str) -> None:
        self.dtype_label = dtype_label
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def match(self, x: object) -> bool:
        if _np is None:
            return False
        dtype = getattr(x, "dtype", None)
        kind = getattr(dtype, "kind", None)
        return kind == self.dtype_label

    def __eq__(self, o: object) -> bool:
        return isinstance(o, TensorData) and o.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)


Categorical = TensorData("U", "Categorical")
Continuous = TensorData("f", "Continuous")
Discrete = TensorData("i", "Discrete")


def _specialize_tensor(
    dimension: int | None,
    internal_type: TensorData | None,
    structure: TensorStructure | None,
):
    return Tensor._specialize(dimension, internal_type, structure)


def _bind_semantic_alias(
    alias_name: str, semantic_type: type[SemanticType]
) -> type[SemanticType]:
    """Bind one preferred display alias to a semantic type object.

    This keeps global semantic-type rendering readable for public aliases such as
    `MatrixContinuousDense` while preserving the underlying specialization singleton.
    The first bound alias wins so alternate access paths do not rewrite display names.
    """

    if not hasattr(semantic_type, "__semantic_display_name__"):
        setattr(semantic_type, "__semantic_display_name__", alias_name)
    return semantic_type


class Tensor(SemanticType):
    """Represents a tensor type with optional specialization flags."""

    __internal_types: dict[
        tuple[int | None, TensorData | None, TensorStructure | None], type[SemanticType]
    ] = {}

    @classmethod
    def _match(cls, x: object) -> bool:
        if _ndarray is not None and isinstance(x, _ndarray):
            return True
        if _spmatrix is not None and isinstance(x, _spmatrix):
            return True
        return False

    @classmethod
    def _specialize(cls, *args: object) -> type[SemanticType]:
        if len(args) != 3:
            raise TypeError("Tensor[...] expects exactly three arguments.")

        dimension, internal_type, structure = args
        if dimension is not None and not isinstance(dimension, int):
            raise TypeError("Tensor[...] dimension must be int | None.")
        if internal_type is not None and not isinstance(internal_type, TensorData):
            raise TypeError("Tensor[...] internal_type must be TensorData | None.")
        if structure is not None and not isinstance(structure, TensorStructure):
            raise TypeError("Tensor[...] structure must be TensorStructure | None.")

        key = (dimension, internal_type, structure)
        try:
            return Tensor.__internal_types[key]
        except KeyError:
            pass

        class TensorImp(Tensor):
            __flags = key

            @classmethod
            def _name(cls) -> str:
                display_name = getattr(cls, "__semantic_display_name__", None)
                if isinstance(display_name, str) and display_name.strip():
                    return display_name
                d, t, s = cls.__flags
                return f"Tensor[{d}, {t}, {s}]"

            @classmethod
            def _flags(cls):
                return cls.__flags

            @classmethod
            def _match(cls, x: object) -> bool:
                if not super()._match(x):
                    return False

                d, t, s = cls.__flags

                if d is not None:
                    shape = getattr(x, "shape", None)
                    if shape is None or len(shape) != d:
                        return False

                if t is not None and not t.match(x):
                    return False

                if s is not None and not s.match(x):
                    return False

                return True

            @classmethod
            def validate(
                cls, value: object, *, sample_k: int = 32
            ) -> "ValidationMismatch | None":
                if sample_k <= 0:
                    raise ValueError(f"sample_k must be >= 1 (got {sample_k}).")

                if cls._match(value):
                    return None

                if not _is_sequence_like(value):
                    return ValidationMismatch(index=0, observed=value)

                dim, tensor_data, _structure = cls.__flags
                if dim == 1:
                    return _validate_vector_like(
                        cast(Sequence[object], value),
                        tensor_data=tensor_data,
                        sample_k=sample_k,
                    )
                if dim == 2:
                    return _validate_matrix_like(
                        cast(Sequence[object], value),
                        tensor_data=tensor_data,
                        sample_k=sample_k,
                    )

                return ValidationMismatch(index=0, observed=value)

            @classmethod
            def _conforms(cls, other: type) -> bool:
                if other is Tensor:
                    return True
                if not _declares_specialization_marker(other, "_TensorImp__flags"):
                    return False

                for fmine, fother in zip(cls.__flags, other.__flags):
                    if fother is None:
                        continue
                    if fmine is None:
                        return False
                    if fmine != fother:
                        return False
                return True

            @classmethod
            def _reduce(cls):
                return (_specialize_tensor, cls.__flags)

        Tensor.__internal_types[key] = TensorImp
        return TensorImp


# Common aliases (API contract).
Vector = _bind_semantic_alias("Vector", Tensor[1, None, None])
VectorContinuous = _bind_semantic_alias("VectorContinuous", Tensor[1, Continuous, None])
VectorDiscrete = _bind_semantic_alias("VectorDiscrete", Tensor[1, Discrete, None])
VectorCategorical = _bind_semantic_alias(
    "VectorCategorical", Tensor[1, Categorical, Dense]
)

Matrix = _bind_semantic_alias("Matrix", Tensor[2, None, None])
MatrixContinuous = _bind_semantic_alias("MatrixContinuous", Tensor[2, Continuous, None])
MatrixContinuousDense = _bind_semantic_alias(
    "MatrixContinuousDense", Tensor[2, Continuous, Dense]
)
MatrixContinuousSparse = _bind_semantic_alias(
    "MatrixContinuousSparse", Tensor[2, Continuous, Sparse]
)


class _MatrixSpecializationAlias:
    """Ergonomic alias enabling `DenseMatrix[Continuous]` style annotations."""

    __slots__ = ("_structure", "_alias_name")

    def __init__(self, *, structure: TensorStructure, alias_name: str) -> None:
        self._structure = structure
        self._alias_name = alias_name

    def __repr__(self) -> str:
        return self._alias_name

    def __getitem__(self, data: TensorData | None):
        if data is not None and not isinstance(data, TensorData):
            raise TypeError(
                f"{self._alias_name}[...] expects TensorData | None "
                f"(got {type(data)!r})."
            )
        return Tensor[2, data, self._structure]


DenseMatrix = _MatrixSpecializationAlias(
    structure=Dense,
    alias_name="DenseMatrix",
)
SparseMatrix = _MatrixSpecializationAlias(
    structure=Sparse,
    alias_name="SparseMatrix",
)


# Refined matrix/sequence semantic families.
class ReducedDimensionalityMatrix(MatrixContinuousDense):
    """Dense continuous matrix with reduced latent dimensions."""


class SelectedFeatureMatrix(MatrixContinuousDense):
    """Dense continuous matrix after feature-selection style transforms."""


class ExpandedFeatureMatrix(MatrixContinuousDense):
    """Dense continuous matrix after feature-expansion style transforms."""


class TokenSeq(Seq[Token]):
    """Sequence of lexical tokens."""


class NormalizedTokenSeq(Seq[NormalizedToken]):
    """Normalized/token-cleaned sequence of tokens."""


class NormalizedDocumentSeq(Seq[Document]):
    """Normalized sequence of documents."""


class TokenFeatureSeq(Seq[FeatureSet]):
    """Token-aligned sequence of feature dictionaries."""


__all__ = [
    # Base
    "SemanticTypeMeta",
    "SemanticType",
    "ValidationMismatch",
    # Text
    "Text",
    "GeneratedText",
    "Prompt",
    "Document",
    "Sentence",
    "Word",
    "Token",
    "NormalizedToken",
    # Generic
    "Seq",
    "Target",
    "Supervised",
    # Tensor
    "Tensor",
    "TensorData",
    "TensorStructure",
    "Dense",
    "Sparse",
    "Continuous",
    "Categorical",
    "Discrete",
    "Vector",
    "VectorContinuous",
    "VectorDiscrete",
    "VectorCategorical",
    "Matrix",
    "MatrixContinuous",
    "MatrixContinuousDense",
    "MatrixContinuousSparse",
    "DenseMatrix",
    "SparseMatrix",
    "ReducedDimensionalityMatrix",
    "SelectedFeatureMatrix",
    "ExpandedFeatureMatrix",
    "TokenSeq",
    "NormalizedTokenSeq",
    "NormalizedDocumentSeq",
    "TokenFeatureSeq",
]


@dataclass(frozen=True, slots=True)
class ValidationMismatch:
    """Best-effort semantic validation mismatch for a concrete value.

    Attributes:
        index: Index within the sampled window where the mismatch was detected.
            Use 0 for container-level mismatches.
        observed: Observed offending value (either the container itself or a sampled element).
    """

    index: int
    observed: object


def _is_sequence_like(x: object) -> bool:
    return isinstance(x, Sequence) and not isinstance(x, (str, bytes))


def _sample_indices(n: int, k: int) -> list[int]:
    """Return deterministic indices to sample within a sequence of length n.

    Policy:
    - Always sample the first `min(k, n)` indices.
    - Additionally sample the last index if it is not already included.
    """

    if n <= 0:
        return []
    m = min(k, n)
    out = list(range(m))
    last = n - 1
    if last not in out:
        out.append(last)
    return out


def _is_bool_scalar(x: object) -> bool:
    if isinstance(x, bool):
        return True
    if _np is None:
        return False
    np_bool = getattr(_np, "bool_", None)
    return isinstance(np_bool, type) and isinstance(x, np_bool)


def _is_number_scalar(x: object) -> bool:
    if _is_bool_scalar(x):
        return False
    if isinstance(x, (int, float)):
        return True
    if _np is None:
        return False
    np_integer = getattr(_np, "integer", None)
    if isinstance(np_integer, type) and isinstance(x, np_integer):
        return True
    np_floating = getattr(_np, "floating", None)
    if isinstance(np_floating, type) and isinstance(x, np_floating):
        return True
    return False


def _is_int_scalar(x: object) -> bool:
    if _is_bool_scalar(x):
        return False
    if isinstance(x, int):
        return True
    if _np is None:
        return False
    np_integer = getattr(_np, "integer", None)
    return isinstance(np_integer, type) and isinstance(x, np_integer)


def _is_scalar_like(x: object) -> bool:
    """Return True for values treated as scalar-ish for tensor modality checks.

    This is intentionally permissive:
    - rejects nested sequences (except strings/bytes),
    - accepts arbitrary objects (including dicts) as scalars.
    """

    return not _is_sequence_like(x)


def _scalar_matches_tensor_data(x: object, *, tensor_data: object | None) -> bool:
    if tensor_data is Continuous:
        return _is_number_scalar(x)
    if tensor_data is Discrete:
        return _is_int_scalar(x)
    if tensor_data is Categorical:
        # Semantically permissive: accept any scalar-like label.
        return True
    return True


def _validate_vector_like(
    seq: Sequence[object], *, tensor_data: object | None, sample_k: int
) -> ValidationMismatch | None:
    if len(seq) == 0:
        return None

    for i in _sample_indices(len(seq), sample_k):
        elem = seq[i]
        if not _is_scalar_like(elem):
            return ValidationMismatch(index=i, observed=elem)
        if not _scalar_matches_tensor_data(elem, tensor_data=tensor_data):
            return ValidationMismatch(index=i, observed=elem)
    return None


def _validate_matrix_like(
    outer: Sequence[object], *, tensor_data: object | None, sample_k: int
) -> ValidationMismatch | None:
    if len(outer) == 0:
        return None

    for i in _sample_indices(len(outer), sample_k):
        row = outer[i]
        if not _is_sequence_like(row):
            return ValidationMismatch(index=i, observed=row)

        inner = cast(Sequence[object], row)
        if len(inner) == 0:
            continue

        for j in _sample_indices(len(inner), sample_k):
            elem = inner[j]
            if not _is_scalar_like(elem):
                return ValidationMismatch(index=i, observed=elem)
            if not _scalar_matches_tensor_data(elem, tensor_data=tensor_data):
                return ValidationMismatch(index=i, observed=elem)

    return None
