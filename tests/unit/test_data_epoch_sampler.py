from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor
from tensorforge.data import DataLoader, EpochRandomSampler, TensorDataset


def rows(n: int = 31) -> TensorDataset:
    return TensorDataset(Tensor(np.arange(n)))


@pytest.mark.parametrize("size", [0, 1, 31])
def test_permutation(size: int) -> None:
    sampler = EpochRandomSampler(rows(size), seed=0)

    assert sampler.epoch == 0
    assert len(sampler) == size

    order = list(sampler)

    assert sorted(order) == list(range(size))
    assert all(type(i) is int for i in order)
    assert list(sampler) == order


def test_epoch_replay_and_iterator_snapshot() -> None:
    sampler = EpochRandomSampler(rows(), seed=42)

    original = list(sampler)

    pending = iter(sampler)

    sampler.set_epoch(7)

    assert list(pending) == original
    assert list(sampler) != original

    sampler.set_epoch(0)

    assert list(sampler) == original

    assert list(EpochRandomSampler(rows(), seed=43)) != original


def test_resume_loader() -> None:
    def batches(epoch: int) -> list[list[int]]:
        sampler.set_epoch(epoch)

        return [x.numpy().tolist() for (x,) in loader]

    dataset = rows()

    sampler = EpochRandomSampler(dataset, seed=42)

    loader = DataLoader(
        dataset,
        8,
        sampler=sampler,
    )

    expected = [batches(i) for i in range(5)]

    assert [len(b) for b in expected[4]] == [8, 8, 8, 7]

    sampler = EpochRandomSampler(dataset, seed=42)

    loader = DataLoader(
        dataset,
        8,
        sampler=sampler,
    )

    assert batches(4) == expected[4]
    assert batches(1) == expected[1]


@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        (np.bool_(False), TypeError),
        (1.5, TypeError),
        ("7", TypeError),
        (None, TypeError),
        (-1, ValueError),
    ],
)
def test_validation(
    value: Any,
    error: type[Exception],
) -> None:
    with pytest.raises(error, match="seed"):
        EpochRandomSampler(rows(), seed=value)

    sampler = EpochRandomSampler(rows(), seed=1)

    sampler.set_epoch(3)

    with pytest.raises(error, match="epoch"):
        sampler.set_epoch(value)

    assert sampler.epoch == 3


def test_numpy_integers() -> None:
    seed: Any = np.uint64(42)
    epoch: Any = np.int64(5)

    sampler = EpochRandomSampler(rows(), seed=seed)

    sampler.set_epoch(epoch)

    assert sampler.seed == 42
    assert sampler.epoch == 5
