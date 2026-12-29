"""Sampling policies for finite datasets."""

import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from tensorforge.data.dataset import Dataset


class Sampler[Item](ABC):
    """A repeatable source of indices or batches with a known length."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of items per traversal."""

    @abstractmethod
    def __iter__(self) -> Iterator[Item]:
        """Start a new traversal."""


def _size(dataset: Dataset[object]) -> int:
    if not isinstance(dataset, Dataset):
        raise TypeError("Expected a Dataset")

    return len(dataset)


class SequentialSampler(Sampler[int]):
    """Visit every local position in ascending order."""

    def __init__(self, dataset: Dataset[object]) -> None:
        self._size = _size(dataset)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self._size))


class RandomSampler(Sampler[int]):
    """Draw uniform local positions from a fixed-size dataset."""

    def __init__(
        self,
        dataset: Dataset[object],
        *,
        replacement: bool = False,
        num_samples: int | None = None,
        generator: np.random.Generator | None = None,
    ) -> None:
        size = _size(dataset)

        if not isinstance(replacement, bool):
            raise TypeError("replacement must be a bool")

        if generator is not None and not isinstance(generator, np.random.Generator):
            raise TypeError("Expected a NumPy Generator")

        count = size if num_samples is None else num_samples

        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError("num_samples must be an integer")

        count = int(count)

        if not 0 <= count <= sys.maxsize:
            raise ValueError("num_samples must be a valid nonnegative length")

        if size == 0 and count:
            raise ValueError("Cannot draw from an empty dataset")

        if not replacement and count > size:
            raise ValueError("Cannot exceed dataset size without replacement")

        self._size = size
        self._count = count
        self._replacement = replacement
        self._rng = np.random.default_rng() if generator is None else generator

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[int]:
        if not self._count:
            return

        if self._replacement:
            for start in range(0, self._count, 1024):
                count = min(1024, self._count - start)
                yield from self._rng.integers(self._size, size=count).tolist()

        elif self._count == self._size:
            yield from map(int, self._rng.permutation(self._size))

        else:
            yield from map(int, self._rng.choice(self._size, self._count, replace=False))


class BatchSampler(Sampler[list[int]]):
    """Group consecutive sampler positions into independently owned lists."""

    def __init__(self, sampler: Sampler[int], batch_size: int, drop_last: bool = False) -> None:
        if not isinstance(sampler, Sampler) or isinstance(sampler, BatchSampler):
            raise TypeError("Expected an unbatched Sampler")

        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
            raise TypeError("batch_size must be an integer")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a bool")

        self._sampler = sampler
        self._batch_size = int(batch_size)
        self._drop_last = drop_last

    @property
    def sampler(self) -> Sampler[int]:
        return self._sampler

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def drop_last(self) -> bool:
        return self._drop_last

    def __len__(self) -> int:
        full, remainder = divmod(len(self.sampler), self.batch_size)

        return full + int(bool(remainder) and not self.drop_last)

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []

        for position in self.sampler:
            batch.append(position)

            if len(batch) == self.batch_size:
                yield batch
                batch = []

        if batch and not self.drop_last:
            yield batch


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")

    if value < 0:
        raise ValueError(f"{name} must be nonnegative")

    return int(value)


class EpochRandomSampler(Sampler[int]):
    """Shuffle all local positions reproducibly for an explicit epoch."""

    def __init__(self, dataset: Dataset[object], *, seed: int) -> None:
        self._size = _size(dataset)
        self._seed = _nonnegative_int(seed, "seed")
        self._epoch = 0

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Select the order for new sampler iterators."""
        self._epoch = _nonnegative_int(epoch, "epoch")

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        sequence = np.random.SeedSequence(
            self.seed,
            spawn_key=(self.epoch,),
        )

        rng = np.random.Generator(np.random.PCG64(sequence))

        return map(int, rng.permutation(self._size))
