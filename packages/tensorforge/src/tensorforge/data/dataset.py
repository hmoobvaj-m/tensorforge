"""Finite datasets with integer indexing."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from tensorforge.tensor import Tensor


class Dataset[Sample](ABC):
    """A finite collection of samples accessed by integer position."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples."""

    @abstractmethod
    def __getitem__(self, index: int) -> Sample:
        """Return one sample or raise IndexError for an invalid position."""

    def __iter__(self) -> Iterator[Sample]:
        """Read samples lazily in index order."""
        for index in range(len(self)):
            yield self[index]


class TensorDataset(Dataset[tuple[Tensor, ...]]):
    """Retrieve aligned samples from tensors sharing a leading dimension."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ValueError("Expected at least one tensor")

        for position, tensor in enumerate(tensors):
            if not isinstance(tensor, Tensor):
                raise TypeError(f"Expected Tensor at position {position}")

            if tensor.ndim == 0:
                raise ValueError(f"Tensor at position {position} has no sample dimension")

            if tensor.shape[0] != tensors[0].shape[0]:
                raise ValueError(f"Sample count mismatch at position {position}")

        self._tensors = tensors

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        """Return the original tensors in constructor order."""
        return self._tensors

    def __len__(self) -> int:
        return self._tensors[0].shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("Expected an integer sample index")

        return tuple(tensor[index] for tensor in self._tensors)
