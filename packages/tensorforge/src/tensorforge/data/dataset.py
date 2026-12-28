"""Finite datasets with integer indexing."""

from abc import ABC, abstractmethod
from collections.abc import Iterator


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
