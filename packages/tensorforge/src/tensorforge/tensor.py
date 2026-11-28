"""CPU-backed tensor representation and numerical operations."""

from __future__ import annotations

from operator import index
from types import NotImplementedType
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

NumericArray = NDArray[np.bool_ | np.integer | np.floating]
_ReductionAxis = int | tuple[int, ...] | None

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


class Tensor:
    """A multidimensional numerical array with independently owned CPU storage."""

    __array_ufunc__ = None

    def __init__(self, data: ArrayLike, *, dtype: DTypeLike | None = None) -> None:
        array = np.asarray(data)
        _validate_dtype(array.dtype)

        target_dtype = array.dtype if dtype is None else np.dtype(dtype)
        _validate_dtype(target_dtype)

        self._data = cast(NumericArray, np.array(array, dtype=target_dtype, copy=True, order="C"))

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

    def reshape(self, *shape: int) -> Tensor:
        """Change shape, preserving row-major element order."""
        if any(dimension < -1 for dimension in shape):
            raise ValueError("Reshape dimensions must be nonnegative or -1")
        return Tensor(self._data.reshape(shape, order="C"))

    def transpose(self, *axes: int) -> Tensor:
        """Permute all axes, reversing their order if no axes are supplied."""
        return Tensor(self._data.transpose(axes or None))

    def flatten(self) -> Tensor:
        """Collapse all dimensions into a one-dimensional tensor."""
        return self.reshape(-1)

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Tensor:
        """Remove singleton dimensions, optionally restricted to specific axes."""
        return Tensor(self._data.squeeze(axis=axis))

    def unsqueeze(self, axis: int) -> Tensor:
        """Insert a singleton dimension at the specified axis."""
        return Tensor(np.expand_dims(self._data, axis=index(axis)))

    def sum(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Sum elements over the specified axes."""
        return Tensor(self._data.sum(axis=_reduction_axes(axis), keepdims=keepdims))

    def mean(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Compute the arithmetic mean over the specified axes."""
        return Tensor(self._data.mean(axis=_reduction_axes(axis), keepdims=keepdims))

    def max(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Find the maximum value over the specified axes."""
        return Tensor(self._data.max(axis=_reduction_axes(axis), keepdims=keepdims))

    def min(self, axis: _ReductionAxis = None, *, keepdims: bool = False) -> Tensor:
        """Find the minimum value over the specified axes."""
        return Tensor(self._data.min(axis=_reduction_axes(axis), keepdims=keepdims))

    def matmul(self, other: Tensor) -> Tensor:
        """Compute a vector, matrix, or batched matrix product."""
        if not isinstance(other, Tensor):
            raise TypeError("matmul() requires another Tensor")
        return Tensor(np.matmul(self._data, other._data))

    def _binary(self, other: object, op: np.ufunc, *, reverse: bool = False) -> Tensor | NotImplementedType:
        """Apply an element-wise operation without mutating either operand."""
        if isinstance(other, Tensor):
            operand = other._data
        elif isinstance(other, np.generic):
            _validate_dtype(other.dtype)
            operand = other
        elif isinstance(other, (bool, int, float)):
            operand = other
        else:
            return NotImplemented

        left, right = (operand, self._data) if reverse else (self._data, operand)
        return Tensor(op(left, right))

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

    def __neg__(self) -> Tensor:
        return Tensor(np.negative(self._data))

    def __matmul__(self, other: object) -> Tensor | NotImplementedType:
        if not isinstance(other, Tensor):
            return NotImplemented
        return self.matmul(other)

    def __rmatmul__(self, other: object) -> Tensor | NotImplementedType:
        if not isinstance(other, Tensor):
            return NotImplemented
        return other.matmul(self)
