"""CPU-backed tensor representation, storage ownership, and arithmetic."""

from __future__ import annotations

from types import NotImplementedType
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

NumericArray = NDArray[np.bool_ | np.integer | np.floating]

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

    def numpy(self) -> NumericArray:
        """Return an independent copy of the tensor's numerical data."""
        return self._data.copy(order="C")

    def item(self) -> bool | int | float:
        """Return a Python scalar from a tensor containing exactly one element."""
        if self.size != 1:
            raise ValueError("item() requires a tensor with exactly one element")
        return self._data.item()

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
