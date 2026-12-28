import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge.data import BatchSampler, RandomSampler, Sampler, SequentialSampler, Subset, TensorDataset


class Positions(Sampler[int]):
    def __init__(self, size: int) -> None:
        self.size = size
        self.reads = 0

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[int]:
        for i in range(self.size):
            self.reads += 1
            yield i


@pytest.mark.parametrize("size", [0, 1, 3, 4, 5, 10])
@pytest.mark.parametrize("drop", [False, True])
def test_boundaries(size: int, drop: bool) -> None:
    source = Positions(size)

    batches = tf.data.BatchSampler(source, 4, drop)

    assert batches.sampler is source
    assert batches.batch_size == 4
    assert batches.drop_last is drop

    stop = size - size % 4 if drop else size

    expected = [list(range(i, min(i + 4, stop))) for i in range(0, stop, 4)]

    assert len(batches) == len(expected)
    assert list(batches) == expected


def test_lazy_and_independent() -> None:
    source = Positions(sys.maxsize)

    batches = BatchSampler(source, 3)

    a, b = iter(batches), iter(batches)

    assert len(batches) == (sys.maxsize + 2) // 3
    assert source.reads == 0

    first = next(a)

    assert source.reads == 3

    assert next(a) == [3, 4, 5]

    assert first == [0, 1, 2]

    first.clear()

    assert next(b) == [0, 1, 2]

    assert source.reads == 9


@pytest.mark.parametrize(
    ("replace", "count"),
    [
        (False, 7),
        (False, 4),
        (True, 23),
    ],
)
def test_random_order(replace: bool, count: int) -> None:
    ds = TensorDataset(tf.Tensor(np.arange(7)))

    rng = np.random.default_rng(42)
    control = np.random.default_rng(42)

    source = RandomSampler(
        ds,
        replacement=replace,
        num_samples=count,
        generator=rng,
    )

    reference = RandomSampler(
        ds,
        replacement=replace,
        num_samples=count,
        generator=control,
    )

    batches = BatchSampler(source, 3)

    for _ in range(2):
        assert [i for batch in batches for i in batch] == list(reference)
        assert rng.bit_generator.state == control.bit_generator.state


def test_subset_positions() -> None:
    view = Subset(
        TensorDataset(tf.Tensor([10, 20, 30])),
        [2, 0, 2],
    )

    batches = BatchSampler(
        SequentialSampler(view),
        2,
    )

    assert list(batches) == [[0, 1], [2]]

    assert [[view[i][0].item() for i in batch] for batch in batches] == [[30, 10], [30]]


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(False),
        1.5,
        "4",
        None,
    ],
)
def test_size_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        BatchSampler(Positions(4), bad)


@pytest.mark.parametrize("size", [0, -1])
def test_size_range(size: int) -> None:
    with pytest.raises(ValueError):
        BatchSampler(Positions(4), size)


def test_invalid_arguments() -> None:
    bad: Any = 1

    with pytest.raises(TypeError):
        BatchSampler(bad, 2)

    with pytest.raises(TypeError):
        BatchSampler(Positions(4), 2, bad)

    nested: Any = BatchSampler(Positions(4), 2)

    with pytest.raises(TypeError):
        BatchSampler(nested, 2)
