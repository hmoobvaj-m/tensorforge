import sys
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge.data import Dataset, RandomSampler, Sampler, SequentialSampler, Subset, TensorDataset


class Rows(Dataset[int]):
    def __init__(self, size: int = 8) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> int:
        raise AssertionError("Sampler loaded a sample")


def test_sequential() -> None:
    sampler = SequentialSampler(Rows())

    assert isinstance(sampler, Sampler)
    assert len(sampler) == 8

    a, b = iter(sampler), iter(sampler)

    assert next(a) == 0
    assert list(b) == list(range(8))
    assert list(a) == list(range(1, 8))


def test_permutations() -> None:
    rng = np.random.default_rng(42)
    control = np.random.default_rng(42)

    sampler = RandomSampler(
        Rows(),
        generator=rng,
    )

    a, b = iter(sampler), iter(sampler)

    assert rng.bit_generator.state == control.bit_generator.state

    first = next(a)

    expected = control.permutation(8).tolist()

    assert list(b) == control.permutation(8).tolist()
    assert [first, *a] == expected
    assert len(sampler) == 8


def test_partial() -> None:
    sampler = RandomSampler(
        Rows(),
        num_samples=3,
        generator=np.random.default_rng(7),
    )

    ids = list(sampler)

    assert len(ids) == len(sampler) == len(set(ids)) == 3

    assert set(ids) <= set(range(8))

    assert all(type(i) is int for i in ids)


def test_replacement_chunks() -> None:
    rng = np.random.default_rng(9)
    control = np.random.default_rng(9)

    sampler = RandomSampler(
        Rows(),
        replacement=True,
        num_samples=2051,
        generator=rng,
    )

    it = iter(sampler)

    block = control.integers(8, size=1024).tolist()

    first = next(it)

    assert rng.bit_generator.state == control.bit_generator.state

    assert [first, *it] == block + control.integers(8, size=1027).tolist()

    assert len(sampler) == 2051


@pytest.mark.parametrize("replacement", [False, True])
def test_empty(replacement: bool) -> None:
    rng = np.random.default_rng(3)

    assert list(SequentialSampler(Rows(0))) == []

    assert (
        list(
            RandomSampler(
                Rows(0),
                replacement=replacement,
                generator=rng,
            )
        )
        == []
    )

    assert (
        list(
            RandomSampler(
                Rows(),
                num_samples=0,
                replacement=replacement,
                generator=rng,
            )
        )
        == []
    )

    assert rng.bit_generator.state == np.random.default_rng(3).bit_generator.state


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        1.5,
        "3",
    ],
)
def test_invalid_count(bad: Any) -> None:
    with pytest.raises(TypeError):
        RandomSampler(Rows(), num_samples=bad)


@pytest.mark.parametrize("count", [-1, 9, sys.maxsize + 1])
def test_invalid_length(count: int) -> None:
    rng = np.random.default_rng(7)

    with pytest.raises(ValueError):
        RandomSampler(
            Rows(),
            num_samples=count,
            generator=rng,
        )

    assert rng.bit_generator.state == np.random.default_rng(7).bit_generator.state


def test_validation() -> None:
    bad: Any = 1

    with pytest.raises(TypeError):
        SequentialSampler(bad)

    with pytest.raises(TypeError):
        RandomSampler(bad)

    with pytest.raises(TypeError):
        RandomSampler(Rows(), replacement=bad)

    with pytest.raises(TypeError):
        RandomSampler(Rows(), generator=bad)

    with pytest.raises(ValueError):
        RandomSampler(
            Rows(0),
            replacement=True,
            num_samples=1,
        )


def test_subset_gradient() -> None:
    x = tf.Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    view = Subset(
        TensorDataset(x),
        [2, 0, 2],
    )

    for i in RandomSampler(view):
        view[i][0].backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [1, 0, 2],
    )
