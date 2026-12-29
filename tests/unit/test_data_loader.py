from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor
from tensorforge.data import DataLoader, Dataset, Sampler, SequentialSampler, TensorDataset


class Rows(Dataset[int]):
    def __init__(self) -> None:
        self.reads: list[int] = []

    def __len__(self) -> int:
        return 5

    def __getitem__(self, index: int) -> int:
        self.reads.append(index)
        return index


def test_lazy_independent_iterators() -> None:
    rows = Rows()

    loader = DataLoader(rows, 2, collate_fn=tuple)

    left, right = iter(loader), iter(loader)

    assert len(loader) == 3
    assert rows.reads == []

    assert next(left) == (0, 1)
    assert rows.reads == [0, 1]

    assert next(right) == (0, 1)

    assert list(left) == [(2, 3), (4,)]
    assert list(right) == [(2, 3), (4,)]


def test_drop_last_skips_reads() -> None:
    rows = Rows()

    assert len(list(DataLoader(rows, 2, drop_last=True))) == 2

    assert rows.reads == [0, 1, 2, 3]


def test_empty() -> None:
    loader = DataLoader(TensorDataset(Tensor(np.empty((0, 3)))))

    assert len(loader) == 0
    assert list(loader) == []


def test_shuffle() -> None:
    rng = np.random.default_rng(42)

    loader = DataLoader(
        Rows(),
        2,
        shuffle=True,
        generator=rng,
    )

    control = np.random.default_rng(42)

    for _ in range(2):
        actual = np.concatenate([x.numpy() for x in loader])

        np.testing.assert_array_equal(
            actual,
            control.permutation(5),
        )


def test_custom_sampler() -> None:
    class Repeat(Sampler[int]):
        def __len__(self) -> int:
            return 3

        def __iter__(self) -> Iterator[int]:
            return iter([1, 0, 1])

    x = Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    loader = DataLoader(
        TensorDataset(x),
        2,
        sampler=Repeat(),
    )

    assert len(loader) == 2

    for (batch,) in loader:
        (batch**2).sum().backward(retain_graph=False)

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [2, 8, 0],
    )


def test_invalid_dataset() -> None:
    invalid: Any = []

    with pytest.raises(TypeError):
        DataLoader(invalid)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"shuffle": 1}, TypeError),
        ({"collate_fn": 0}, TypeError),
        (
            {
                "shuffle": True,
                "sampler": SequentialSampler(Rows()),
            },
            ValueError,
        ),
        ({"generator": np.random.default_rng(1)}, ValueError),
        ({"shuffle": True, "generator": 1}, TypeError),
        ({"batch_size": 0}, ValueError),
        ({"drop_last": 1}, TypeError),
        ({"sampler": [1]}, TypeError),
    ],
)
def test_invalid_options(
    options: dict[str, Any],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        DataLoader(Rows(), **options)
