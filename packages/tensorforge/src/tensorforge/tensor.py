"""CPU-backed tensor representation and storage ownership."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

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

    def __init__(self, data: ArrayLike, *, dtype: DTypeLike | None = None) -> None:
        array = np.asarray(data)
        _validate_dtype(array.dtype)

        target_dtype = array.dtype if dtype is None else np.dtype(dtype)
        _validate_dtype(target_dtype)

        self._data: NDArray[np.generic] = np.array(array, dtype=target_dtype, copy=True, order="C")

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

    def numpy(self) -> NDArray[np.generic]:
        """Return an independent copy of the tensor's numerical data."""
        return self._data.copy(order="C")

    def item(self) -> bool | int | float:
        """Return a Python scalar from a tensor containing exactly one element."""
        if self.size != 1:
            raise ValueError("item() requires a tensor with exactly one element")
        return self._data.item()
