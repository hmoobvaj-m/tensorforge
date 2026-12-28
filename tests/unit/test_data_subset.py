from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge.data import Dataset, Subset, TensorDataset, random_split


class Rows(Dataset[int]):
    def __init__(self, size: int = 10) -> None:
        self.size = size
        self.reads: list[int] = []

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> int:
        self.reads.append(index)
        return index


def test_nested_lazy_snapshot() -> None:
    rows = Rows()

    ids = [4, -1, 4]

    view = Subset(rows, ids)

    ids.clear()

    child = Subset(view, [1, 0, 2])

    assert child.dataset is view
    assert view.dataset is rows

    assert view.indices == (4, 9, 4)
    assert rows.reads == []

    assert child[-1] == 4
    assert list(child) == [9, 4, 4]

    assert rows.reads == [4, 9, 4, 4]


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(False),
        1.5,
        slice(None),
        None,
    ],
)
def test_invalid_index(bad: Any) -> None:
    with pytest.raises(TypeError):
        Subset(Rows(), [bad])

    with pytest.raises(TypeError):
        _ = Subset(Rows(), [1])[bad]


@pytest.mark.parametrize("index", [-11, 10])
def test_bounds(index: int) -> None:
    with pytest.raises(IndexError):
        Subset(Rows(), [index])

    with pytest.raises(IndexError):
        _ = Subset(Rows(), [1])[index]


def test_empty() -> None:
    a, b = random_split(Rows(0), [0, 0])

    assert list(a) == list(b) == []

    with pytest.raises(IndexError):
        _ = a[0]


def test_gradient() -> None:
    x = tf.Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    view = Subset(
        TensorDataset(x),
        [2, 0, 2],
    )

    loss = view[0][0] + view[1][0] + view[2][0]

    loss.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [1, 0, 2],
    )


@pytest.mark.parametrize(
    ("size", "parts", "expected"),
    [
        (10, [7, 2, 1], [7, 2, 1]),
        (11, [0.8, 0.1, 0.1], [9, 1, 1]),
        (3, [0.0, 0.5, 0.5], [0, 2, 1]),
        (7, [0.5, 0.3, 0.2], [4, 2, 1]),
        (10, [0.8, 0.2], [8, 2]),
    ],
)
def test_partitions(
    size: int,
    parts: list[int | float],
    expected: list[int],
) -> None:
    rows = Rows(size)

    splits = random_split(
        rows,
        parts,
        generator=np.random.default_rng(42),
    )

    assert rows.reads == []

    assert [len(s) for s in splits] == expected

    ids = [i for s in splits for i in s.indices]

    assert sorted(ids) == list(range(size))

    assert ids == np.random.default_rng(42).permutation(size).tolist()


@pytest.mark.parametrize(
    "parts",
    [
        [],
        [1, 2],
        [-1, 11],
        [0.2, 0.3],
        [float("nan")],
        [1.1, -0.1],
    ],
)
def test_bad_lengths_preserve_rng(parts: list[int | float]) -> None:
    rng = np.random.default_rng(9)

    with pytest.raises(ValueError):
        random_split(Rows(), parts, generator=rng)

    assert rng.bit_generator.state == np.random.default_rng(9).bit_generator.state


@pytest.mark.parametrize(
    "parts",
    [
        [True, 9],
        [1, 0.5],
        ["10"],
    ],
)
def test_invalid_types(parts: Any) -> None:
    with pytest.raises(TypeError):
        random_split(Rows(), parts)


def test_invalid_arguments() -> None:
    invalid: Any = 42

    with pytest.raises(TypeError):
        Subset(invalid, [])

    with pytest.raises(TypeError):
        random_split(invalid, [10])

    with pytest.raises(TypeError):
        random_split(Rows(), [10], generator=invalid)
