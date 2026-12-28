from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge.data import TensorDataset, default_collate


def test_nested() -> None:
    rows = [
        {
            "x": [1, ("a", True)],
            "id": 4,
        },
        {
            "id": 5,
            "x": [2, ("b", False)],
        },
    ]

    out = tf.data.default_collate(iter(rows))

    assert list(out) == ["x", "id"]

    assert isinstance(out["x"], list)
    assert isinstance(out["x"][1], tuple)

    assert out["x"][1][0] == ["a", "b"]

    assert out["x"][1][1].numpy().tolist() == [
        True,
        False,
    ]

    assert out["id"].numpy().tolist() == [4, 5]


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (1, np.int64),
        (1.5, np.float64),
        (False, np.bool_),
        (np.float32(1), np.float32),
        (np.int16(2), np.int16),
    ],
)
def test_scalar(value: Any, dtype: type) -> None:
    result = default_collate([value])

    assert result.shape == (1,)
    assert result.dtype == dtype
    assert result.item() == value


def test_arrays() -> None:
    x = np.arange(
        6,
        dtype=np.float32,
    )[::-1]

    batch = default_collate([x, x])

    x.fill(0)

    assert batch.dtype == np.float32

    np.testing.assert_array_equal(
        batch.numpy(),
        [[5, 4, 3, 2, 1, 0]] * 2,
    )


def test_tensor_dataset() -> None:
    x = tf.Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    ds = TensorDataset(
        x,
        tf.Tensor([0, 1, 2]),
    )

    data, labels = default_collate(ds[i] for i in [2, 0, 2])

    np.testing.assert_array_equal(
        labels.numpy(),
        [2, 0, 2],
    )

    (data**2).sum().backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [2, 0, 12],
    )

    with tf.no_grad():
        assert not default_collate([x]).requires_grad


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"a": 1}, {"b": 2}],
        [[1], []],
        [(1,), (1, 2)],
        [tf.Tensor(1), tf.Tensor([1])],
        [np.zeros(2), np.zeros(3)],
    ],
)
def test_invalid_structure(rows: list[Any]) -> None:
    with pytest.raises(ValueError):
        default_collate(rows)


@pytest.mark.parametrize(
    "rows",
    [
        [1, True],
        [1, 2.0],
        [None],
        [tf.Tensor(1), 1],
        [[], ()],
        [np.array([1]), np.array([1.0])],
        [np.array(["a"])],
        [np.array([None])],
        [tf.Tensor(1), tf.Tensor(1.0)],
    ],
)
def test_invalid_type(rows: list[Any]) -> None:
    with pytest.raises(TypeError):
        default_collate(rows)
