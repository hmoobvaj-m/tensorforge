"""Single-process minibatch loading."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from tensorforge.data.collate import default_collate
from tensorforge.data.dataset import Dataset
from tensorforge.data.sampler import BatchSampler, RandomSampler, Sampler, SequentialSampler


class DataLoader[Sample]:
    """Read a finite dataset one batch at a time."""

    def __init__(
        self,
        dataset: Dataset[Sample],
        batch_size: int = 1,
        *,
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        drop_last: bool = False,
        collate_fn: Callable[[list[Sample]], Any] = default_collate,
        generator: np.random.Generator | None = None,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("Expected a Dataset")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool")

        if not callable(collate_fn):
            raise TypeError("collate_fn must be callable")

        if sampler is not None and shuffle:
            raise ValueError("sampler and shuffle are mutually exclusive")

        if generator is not None and not shuffle:
            raise ValueError("generator requires shuffle=True")

        if sampler is None:
            sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)

        self._dataset = dataset
        self._batches = BatchSampler(sampler, batch_size, drop_last)
        self._collate = collate_fn

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self) -> Iterator[Any]:
        for indices in self._batches:
            yield self._collate([self._dataset[i] for i in indices])
