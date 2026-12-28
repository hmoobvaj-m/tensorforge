"""Position-based subsets and reproducible partitions."""

from collections.abc import Iterable
from fractions import Fraction
from math import isclose

import numpy as np

from tensorforge.data.dataset import Dataset


def _position(value: int, size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("Expected an integer index")

    i = int(value)

    if not -size <= i < size:
        raise IndexError("Dataset index out of range")

    return i % size


class Subset[Sample](Dataset[Sample]):
    """Read selected positions from a dataset without copying its samples."""

    def __init__(self, dataset: Dataset[Sample], indices: Iterable[int]) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("Expected a Dataset")

        size = len(dataset)

        self._dataset = dataset
        self._indices = tuple(_position(i, size) for i in indices)

    @property
    def dataset(self) -> Dataset[Sample]:
        return self._dataset

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> Sample:
        return self._dataset[self._indices[_position(index, len(self))]]


def _sizes(size: int, lengths: Iterable[int | float]) -> list[int]:
    parts = tuple(lengths)

    if not parts:
        raise ValueError("Expected at least one partition")

    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in parts):
        counts = [int(v) for v in parts]

        if min(counts) < 0 or sum(counts) != size:
            raise ValueError("Counts must be nonnegative and sum to the dataset length")

        return counts

    if not all(isinstance(v, (float, np.floating)) for v in parts):
        raise TypeError("Use all integer counts or all floating-point fractions")

    if not all(0 <= v <= 1 for v in parts):
        raise ValueError("Fractions must be in [0, 1]")

    weights = [Fraction(str(v)) for v in parts]
    total = sum(weights, Fraction())

    if not isclose(float(total), 1.0, rel_tol=1e-7):
        raise ValueError("Fractions must sum to one")

    quotas = [size * w / total for w in weights]
    counts = [int(q) for q in quotas]

    priority = sorted(
        range(len(parts)),
        key=lambda i: quotas[i] - counts[i],
        reverse=True,
    )

    for i in priority[: size - sum(counts)]:
        counts[i] += 1

    return counts


def random_split[Sample](
    dataset: Dataset[Sample],
    lengths: Iterable[int | float],
    *,
    generator: np.random.Generator | None = None,
) -> list[Subset[Sample]]:
    """Partition a single permutation of the dataset positions."""
    if not isinstance(dataset, Dataset):
        raise TypeError("Expected a Dataset")

    if generator is not None and not isinstance(generator, np.random.Generator):
        raise TypeError("Expected a NumPy Generator")

    size = len(dataset)
    counts = _sizes(size, lengths)

    rng = np.random.default_rng() if generator is None else generator

    order = rng.permutation(size).tolist()

    result: list[Subset[Sample]] = []
    start = 0

    for count in counts:
        result.append(Subset(dataset, order[start : start + count]))
        start += count

    return result
