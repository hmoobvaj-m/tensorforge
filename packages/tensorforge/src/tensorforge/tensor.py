"""CPU-backed tensor representation, numerical operations, and gradient tracking."""

from __future__ import annotations

from collections.abc import Iterable
from math import erfc, sqrt
from operator import index
from types import EllipsisType, NotImplementedType
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from tensorforge._autograd import Edge, is_grad_enabled
from tensorforge._autograd import backward as run_backward
from tensorforge._grad_rules import (
    BasicIndex,
    abs_pullback,
    bce_pullback,
    binary_pullback,
    gelu_pullback,
    indexing_pullback,
    matmul_pullback,
    negative_pullback,
    nll_pullback,
    rectifier_pullback,
    reduction_pullback,
    reshape_pullback,
    robust_pullback,
    sigmoid_pullback,
    softmax_pullback,
    stack_pullback,
    tanh_pullback,
    transpose_pullback,
)

NumericArray = NDArray[np.bool_ | np.integer | np.floating]
_ReductionAxis = int | tuple[int, ...] | None
_Operand = NumericArray | np.generic | bool | int | float

_SUPPORTED_DTYPES = (
    np.bool_,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.longlong,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.ulonglong,
    np.float16,
    np.float32,
    np.float64,
)


def _validate_dtype(dtype: np.dtype[np.generic]) -> None:
    if dtype.type not in _SUPPORTED_DTYPES:
        raise TypeError(f"Unsupported tensor dtype: {dtype}")


def _reduction_axes(axis: _ReductionAxis) -> tuple[int, ...] | None:
    """Normalize explicit axes to avoid scalar-specific NumPy shortcuts."""
    return axis if axis is None or isinstance(axis, tuple) else (axis,)


def _validate_slope(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError("negative_slope must be a real scalar")

    slope = float(value)

    if not np.isfinite(slope):
        raise ValueError("negative_slope must be finite")

    return slope


def _softmax_axis(axis: int) -> int:
    if isinstance(axis, (bool, np.bool_)):
        raise TypeError("axis must be an integer")

    return index(axis)


GELUMode = Literal["none", "tanh"]


def _gelu_mode(mode: GELUMode) -> GELUMode:
    if not isinstance(mode, str):
        raise TypeError("approximate must be a string")

    if mode not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")

    return mode


def _index_integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("Expected a non-boolean integer index")
    return index(value)


def _basic_index(key: object) -> BasicIndex:
    parts = key if isinstance(key, tuple) else (key,)
    normalized: list[int | slice | EllipsisType | None] = []

    for part in parts:
        if part is None or isinstance(part, EllipsisType):
            normalized.append(part)
        elif isinstance(part, slice):
            bounds = (part.start, part.stop, part.step)
            normalized.append(slice(*(None if v is None else _index_integer(v) for v in bounds)))
        else:
            normalized.append(_index_integer(part))

    return tuple(normalized)


class Tensor:
    """A multidimensional numerical array with independently owned CPU storage."""

    __array_ufunc__ = None
    __iter__ = None  # Disable implicit sequence iteration through __getitem__.

    def __init__(
        self, data: ArrayLike, *, dtype: DTypeLike | None = None, requires_grad: bool = False
    ) -> None:
        array = np.asarray(data)
        _validate_dtype(array.dtype)

        target_dtype = array.dtype if dtype is None else np.dtype(dtype)
        _validate_dtype(target_dtype)

        if not isinstance(requires_grad, bool):
            raise TypeError("requires_grad must be a bool")
        if requires_grad and not np.issubdtype(target_dtype, np.floating):
            raise TypeError("Gradient tracking requires a floating-point dtype")

        self._data = cast(NumericArray, np.array(array, dtype=target_dtype, copy=True, order="C"))
        self._requires_grad = requires_grad
        self._grad: NumericArray | None = None
        self._version = 0
        self._released = False
        self._edges: tuple[Edge, ...] = ()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def dtype(self) -> np.dtype[np.generic]:
        return self._data.dtype

    @property
    def device(self) -> Literal["cpu"]:
        return "cpu"

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def is_leaf(self) -> bool:
        return not self._released and not self._edges

    @property
    def grad(self) -> Tensor | None:
        """Return a detached copy of the accumulated leaf gradient."""
        return None if self._grad is None else Tensor(self._grad)

    @property
    def T(self) -> Tensor:
        """Return a tensor with all axes reversed."""
        return self.transpose()

    def numpy(self) -> NumericArray:
        """Return an independent copy of the tensor's numerical data."""
        return self._data.copy(order="C")

    def item(self) -> bool | int | float:
        """Return a Python scalar from a tensor containing exactly one element."""
        if self.size != 1:
            raise ValueError("item() requires a tensor with exactly one element")
        return self._data.item()

    def detach(self) -> Tensor:
        """Return an independently owned tensor without graph history."""
        return Tensor(self._data)

    def _replace_data(self, data: NumericArray, *, clear_grad: bool = True) -> None:
        """Take ownership of a validated, independent array for this leaf."""
        self._data = data
        self._version += 1

        if clear_grad:
            self._grad = None

    def zero_grad(self) -> None:
        """Clear this tensor's accumulated gradient."""
        self._grad = None

    def backward(self, gradient: Tensor | None = None, *, retain_graph: bool = True) -> None:
        """Backpropagate a scalar seed or an explicit output-shaped gradient."""
        if not isinstance(retain_graph, bool):
            raise TypeError("retain_graph must be a bool")

        if not self.requires_grad:
            raise RuntimeError("backward() requires a gradient-tracked tensor")

        if gradient is None:
            if self.ndim != 0:
                raise ValueError("Non-scalar outputs require an explicit gradient")
            seed = cast(NumericArray, np.ones_like(self._data))
        else:
            if not isinstance(gradient, Tensor):
                raise TypeError("gradient must be a Tensor")
            if gradient.requires_grad:
                raise ValueError("Higher-order differentiation is not supported")
            if gradient.shape != self.shape:
                raise ValueError("Gradient shape must match the output shape")
            if gradient.dtype != self.dtype:
                raise TypeError("Gradient dtype must match the output dtype")

            seed = gradient.numpy()

        run_backward(self, seed, retain_graph=retain_graph)

    def _reduce(self, op: str, axis: _ReductionAxis, keepdims: bool) -> Tensor:
        axes = _reduction_axes(axis)
        data = getattr(self._data, op)(axis=axes, keepdims=keepdims)
        result = Tensor(data, requires_grad=is_grad_enabled() and self.requires_grad)

        if result.requires_grad:
            result._edges = (Edge(self, reduction_pullback(op, self._data, result._data, axes)),)

        return result

    def __getitem__(self, key: object) -> Tensor:
        """Select a basic index into independent tensor storage."""
        selection = _basic_index(key)
        result = Tensor(self._data[selection], requires_grad=is_grad_enabled() and self.requires_grad)

        if result.requires_grad:
            result._edges = (Edge(self, indexing_pullback(self.shape, selection)),)

        return result

    def _reshape_result(self, data: NumericArray) -> Tensor:
        result = Tensor(data, requires_grad=is_grad_enabled() and self.requires_grad)
        if result.requires_grad:
            result._edges = (Edge(self, reshape_pullback(self.shape)),)
        return result

    def reshape(self, *shape: int) -> Tensor:
        """Change shape, preserving row-major element order."""
        if any(dimension < -1 for dimension in shape):
            raise ValueError("Reshape dimensions must be nonnegative or -1")
        return self._reshape_result(self._data.reshape(shape, order="C"))

    def transpose(self, *axes: int) -> Tensor:
        """Permute all axes, reversing their order if no axes are supplied."""
        result = Tensor(
            self._data.transpose(axes or None), requires_grad=is_grad_enabled() and self.requires_grad
        )
        if result.requires_grad:
            result._edges = (Edge(self, transpose_pullback(axes, self.ndim)),)
        return result

    def flatten(self) -> Tensor:
        """Collapse all dimensions into a one-dimensional tensor."""
        return self.reshape(-1)

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Tensor:
        """Remove singleton dimensions, optionally restricted to specific axes."""
        return self._reshape_result(self._data.squeeze(axis=axis))

    def unsqueeze(self, axis: int) -> Tensor:
        """Insert a singleton dimension at the specified axis."""
        return self._reshape_result(np.expand_dims(self._data, axis=index(axis)))

    def sum(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Sum elements over the specified axes."""
        return self._reduce("sum", axis, keepdims)

    def mean(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Compute the arithmetic mean over the specified axes."""
        return self._reduce("mean", axis, keepdims)

    def max(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Find the maximum value over the specified axes."""
        return self._reduce("max", axis, keepdims)

    def min(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Find the minimum value over the specified axes."""
        return self._reduce("min", axis, keepdims)

    def softmax(self, axis: int = -1) -> Tensor:
        """Normalize logits into probabilities along one axis."""
        return self._softmax(axis, log=False)

    def log_softmax(self, axis: int = -1) -> Tensor:
        """Compute normalized log probabilities directly."""
        return self._softmax(axis, log=True)

    def _softmax(self, axis: int, *, log: bool) -> Tensor:
        if self.dtype.kind != "f":
            raise TypeError("Softmax requires a floating-point tensor")

        axis = _softmax_axis(axis)
        rank = max(self.ndim, 1)

        if not -rank <= axis < rank:
            raise IndexError("Softmax axis out of range")

        x = self._data.astype(np.float32) if self.dtype == np.float16 else self._data

        x = np.atleast_1d(x)

        with np.errstate(under="ignore"):
            shifted = x - np.max(
                x,
                axis=axis,
                keepdims=True,
                initial=-np.inf,
            )

            weights = np.exp(shifted)

            total = weights.sum(
                axis=axis,
                keepdims=True,
            )

            data = shifted - np.log(total) if log and x.size else weights / total

            result = Tensor(
                data.reshape(self.shape),
                dtype=self.dtype,
                requires_grad=is_grad_enabled() and self.requires_grad,
            )

            if result.requires_grad:
                probs = weights / total if log else data

                result._edges = (
                    Edge(
                        self,
                        softmax_pullback(probs, axis, log=log),
                    ),
                )

        return result

    def silu(self) -> Tensor:
        """Apply the sigmoid-weighted linear unit."""
        return self * self.sigmoid()

    def gelu(self, approximate: GELUMode = "none") -> Tensor:
        """Apply exact or tanh-approximated GELU."""
        mode = _gelu_mode(approximate)

        if self.dtype.kind != "f":
            raise TypeError("GELU requires a floating-point tensor")

        # Only the gate saturates. Preserve the original linear factor.
        x = self._data.astype(np.float32) if self.dtype == np.float16 else self._data

        u = np.asarray(np.clip(x, -40.0, 40.0))

        with np.errstate(under="ignore"):
            if mode == "none":
                root_two = sqrt(2)

                gate = np.fromiter(
                    (0.5 * erfc(-float(v) / root_two) for v in u.flat),
                    dtype=u.dtype,
                    count=u.size,
                ).reshape(u.shape)

            else:
                t = np.tanh(sqrt(2 / np.pi) * u * (1 + 0.044715 * u * u))

                gate = np.asarray(0.5 * (1 + t))

            result = Tensor(
                x * gate,
                dtype=self.dtype,
                requires_grad=is_grad_enabled() and self.requires_grad,
            )

            if result.requires_grad:
                result._edges = (
                    Edge(
                        self,
                        gelu_pullback(u, gate, mode == "tanh"),
                    ),
                )

        return result

    def sigmoid(self) -> Tensor:
        """Evaluate sigmoid using only nonpositive exponents."""
        if self.dtype.kind != "f":
            raise TypeError("Sigmoid requires a floating-point tensor")

        x = self._data.astype(np.float32) if self.dtype == np.float16 else self._data

        with np.errstate(under="ignore"):
            z = np.exp(-np.abs(x))
            data = np.where(x >= 0, 1.0, z) / (1 + z)

            result = Tensor(
                data,
                dtype=self.dtype,
                requires_grad=is_grad_enabled() and self.requires_grad,
            )

        if result.requires_grad:
            result._edges = (Edge(self, sigmoid_pullback(result._data)),)

        return result

    def tanh(self) -> Tensor:
        """Compute the hyperbolic tangent."""
        if self.dtype.kind != "f":
            raise TypeError("Tanh requires a floating-point tensor")

        result = Tensor(
            np.tanh(self._data),
            requires_grad=is_grad_enabled() and self.requires_grad,
        )

        if result.requires_grad:
            result._edges = (Edge(self, tanh_pullback(result._data)),)

        return result

    def relu(self) -> Tensor:
        """Clamp negative values to zero."""
        return self._rectify(None)

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        """Scale the nonpositive branch by negative_slope."""
        return self._rectify(_validate_slope(negative_slope))

    def _rectify(self, slope: float | None) -> Tensor:
        if self.dtype.kind != "f":
            raise TypeError("Rectifiers require a floating-point tensor")

        if slope is None:
            data = np.maximum(self._data, 0)
        else:
            data = self._data.copy()
            np.multiply(self._data, slope, out=data, where=self._data <= 0)

        result = Tensor(data, requires_grad=is_grad_enabled() and self.requires_grad)

        if result.requires_grad:
            result._edges = (Edge(self, rectifier_pullback(self._data, slope)),)

        return result

    def matmul(self, other: Tensor) -> Tensor:
        """Compute a vector, matrix, or batched matrix product."""
        if not isinstance(other, Tensor):
            raise TypeError("matmul() requires another Tensor")

        a, b = self._data, other._data

        result = Tensor(
            np.matmul(a, b),
            requires_grad=is_grad_enabled() and (self.requires_grad or other.requires_grad),
        )

        if not result.requires_grad:
            return result

        edges: list[Edge] = []

        if self.requires_grad:
            edges.append(Edge(self, matmul_pullback(a, b, left=True)))

        if other.requires_grad:
            edges.append(Edge(other, matmul_pullback(a, b, left=False)))

        result._edges = tuple(edges)
        return result

    def _binary(self, other: object, op: np.ufunc, *, reverse: bool = False) -> Tensor | NotImplementedType:
        """Apply an element-wise operation without mutating either operand."""
        operand: _Operand

        if isinstance(other, Tensor):
            operand = other._data
        elif isinstance(other, np.generic):
            _validate_dtype(other.dtype)
            operand = other
        elif isinstance(other, (bool, int, float)):
            operand = other
        else:
            return NotImplemented

        tracked = self.requires_grad or (isinstance(other, Tensor) and other.requires_grad)

        left, right = (operand, self._data) if reverse else (self._data, operand)
        result = Tensor(op(left, right), requires_grad=is_grad_enabled() and tracked)

        if not result.requires_grad:
            return result

        edges: list[Edge] = []

        if self.requires_grad:
            edges.append(Edge(self, binary_pullback(op, left, right, result._data, wrt_left=not reverse)))
        if isinstance(other, Tensor) and other.requires_grad:
            edges.append(Edge(other, binary_pullback(op, left, right, result._data, wrt_left=reverse)))

        result._edges = tuple(edges)
        return result

    def __add__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.add)

    def __radd__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.add, reverse=True)

    def __sub__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.subtract)

    def __rsub__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.subtract, reverse=True)

    def __mul__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.multiply)

    def __rmul__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.multiply, reverse=True)

    def __truediv__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.true_divide)

    def __rtruediv__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.true_divide, reverse=True)

    def __pow__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.power)

    def __rpow__(self, other: object) -> Tensor | NotImplementedType:
        return self._binary(other, np.power, reverse=True)

    def _loss_cast(self, dtype: DTypeLike) -> Tensor:
        """Keep the graph connected when changing loss precision."""
        if self.dtype == dtype:
            return self

        result = Tensor(
            self._data,
            dtype=dtype,
            requires_grad=is_grad_enabled() and self.requires_grad,
        )

        if result.requires_grad:
            result._edges = (Edge(self, lambda gradient: gradient),)

        return result

    def _nll(
        self,
        target: Tensor,
        axis: int,
        ignore_index: int,
        reduction: str,
    ) -> Tensor:
        labels = target._data
        valid = np.asarray(labels != ignore_index)

        if np.any(valid & ((labels < 0) | (labels >= self.shape[axis]))):
            raise ValueError("Target class index out of range")

        indices = np.expand_dims(
            np.where(valid, labels, 0).astype(np.intp),
            axis,
        )

        selected = np.take_along_axis(
            self._data,
            indices,
            axis=axis,
        ).squeeze(axis)

        values = np.where(valid, np.negative(selected), 0)

        divisor = int(np.count_nonzero(valid)) if reduction == "mean" else 1

        if divisor == 0:
            raise ValueError("Mean NLL requires at least one valid target")

        if reduction != "none":
            values = values.sum(dtype=np.float64) / divisor

        result = Tensor(
            values,
            dtype=self.dtype,
            requires_grad=is_grad_enabled() and self.requires_grad,
        )

        if result.requires_grad:
            result._edges = (
                Edge(
                    self,
                    nll_pullback(self.shape, axis, indices, valid, divisor),
                ),
            )

        return result

    def _bce(self, target: Tensor, *, logits: bool) -> Tensor:
        x = self._data.astype(np.float64, copy=False)
        y = target._data.astype(np.float64, copy=False)

        if not np.all((y >= 0) & (y <= 1)):
            raise ValueError("BCE targets must be in [0, 1]")

        if not np.isfinite(x).all():
            raise ValueError("BCE predictions must be finite")

        edges: list[Edge] = []

        track_x = is_grad_enabled() and self.requires_grad
        track_y = is_grad_enabled() and target.requires_grad

        if logits:
            with np.errstate(under="ignore"):
                tail = np.exp(-np.abs(x))

                values = np.maximum(x, 0) - x * y + np.log1p(tail)

                if track_x:
                    small = tail / (1 + tail)

                    dx = np.where(
                        x >= 0,
                        (1 - y) - small,
                        small - y,
                    )

                    edges.append(Edge(self, bce_pullback(dx)))

            if track_y:
                edges.append(Edge(target, bce_pullback(-x)))

        else:
            if np.any((x < 0) | (x > 1)):
                raise ValueError("BCE probabilities must be in [0, 1]")

            with np.errstate(divide="ignore"):
                positive = np.maximum(np.log(x), -100.0)
                negative = np.maximum(np.log1p(-x), -100.0)

            values = -y * positive - (1 - y) * negative

            if track_x:
                dx = (x - y) / np.maximum(x * (1 - x), 1e-12)
                edges.append(Edge(self, bce_pullback(dx)))

            if track_y:
                edges.append(Edge(target, bce_pullback(negative - positive)))

        result = Tensor(values, dtype=self.dtype, requires_grad=bool(edges))
        result._edges = tuple(edges)

        return result

    def _robust_penalty(self, threshold: float, *, smooth_l1: bool) -> Tensor:
        """Evaluate a positive-threshold penalty without squaring large residuals."""
        magnitude = np.abs(self._data.astype(np.float64, copy=False))
        clipped = np.minimum(magnitude, threshold)

        scale = clipped / threshold if smooth_l1 else clipped
        values = (magnitude - 0.5 * clipped) * scale

        result = Tensor(
            values,
            dtype=self.dtype,
            requires_grad=is_grad_enabled() and self.requires_grad,
        )

        if result.requires_grad:
            slope = np.asarray(scale, dtype=self._data.dtype)
            result._edges = (Edge(self, robust_pullback(self._data, slope)),)

        return result

    def abs(self) -> Tensor:
        """Element-wise magnitude for floating-point tensors."""
        if self.dtype.kind != "f":
            raise TypeError("abs requires a floating-point tensor")

        result = Tensor(
            np.abs(self._data),
            requires_grad=is_grad_enabled() and self.requires_grad,
        )

        if result.requires_grad:
            result._edges = (Edge(self, abs_pullback(self._data)),)

        return result

    def __abs__(self) -> Tensor:
        return self.abs()

    def __neg__(self) -> Tensor:
        result = Tensor(np.negative(self._data), requires_grad=is_grad_enabled() and self.requires_grad)

        if result.requires_grad:
            result._edges = (Edge(self, negative_pullback),)

        return result

    def __matmul__(self, other: object) -> Tensor | NotImplementedType:
        if not isinstance(other, Tensor):
            return NotImplemented
        return self.matmul(other)

    def __rmatmul__(self, other: object) -> Tensor | NotImplementedType:
        if not isinstance(other, Tensor):
            return NotImplemented
        return other.matmul(self)


def stack(tensors: Iterable[Tensor], axis: int = 0) -> Tensor:
    """Join equally shaped tensors of one dtype along a new axis."""
    inputs = tuple(tensors)

    if not inputs:
        raise ValueError("stack requires at least one tensor")

    first = inputs[0]

    for item in inputs:
        if not isinstance(item, Tensor):
            raise TypeError("stack expects Tensor inputs")

        if item.shape != first.shape:
            raise ValueError("stack requires identical shapes")

        if item.dtype != first.dtype:
            raise TypeError("stack requires identical dtypes")

    dim = _index_integer(axis)
    rank = first.ndim + 1

    if not -rank <= dim < rank:
        raise IndexError("stack axis out of range")

    dim %= rank

    data = np.stack(
        [item._data for item in inputs],
        axis=dim,
    )

    track = is_grad_enabled() and any(item.requires_grad for item in inputs)

    result = Tensor(
        data,
        dtype=first.dtype,
        requires_grad=track,
    )

    if track:
        result._edges = tuple(
            Edge(item, stack_pullback(dim, i)) for i, item in enumerate(inputs) if item.requires_grad
        )

    return result
