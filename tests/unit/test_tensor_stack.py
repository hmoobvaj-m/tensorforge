from typing import Any

import numpy as np
import pytest
import tensorforge as tf


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ],
)
def test_scalar_generator(dtype: type) -> None:
    result = tf.stack(tf.Tensor(v, dtype=dtype) for v in (0, 1))

    assert result.dtype == dtype
    assert result.shape == (2,)
    assert not result.requires_grad

    np.testing.assert_array_equal(
        result.numpy(),
        [0, 1],
    )


def test_single_empty() -> None:
    x = tf.Tensor(
        np.empty((2, 0)),
        requires_grad=True,
    )

    y = tf.stack([x], -1)

    assert y.shape == (2, 0, 1)

    y.sum().backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape


def test_mixed_tracking_and_repeated_parent() -> None:
    x = tf.Tensor(
        [1.0, 2.0],
        requires_grad=True,
    )

    c = tf.Tensor([3.0, 4.0])

    y = tf.stack(
        [c, x, c, x],
        axis=1,
    )

    y.backward(
        tf.Tensor(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        )
    )

    assert x.grad is not None
    assert c.grad is None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [6, 14],
    )


def test_storage_and_version() -> None:
    x = tf.nn.Parameter([2.0])

    with tf.no_grad():
        assert not tf.stack([x]).requires_grad

    y = tf.stack([x])

    tf.nn.init.zeros_(x)

    np.testing.assert_array_equal(
        y.numpy(),
        [[2]],
    )

    with pytest.raises(RuntimeError, match="changed after forward"):
        y.sum().backward()

    assert x.grad is None


@pytest.mark.parametrize("axis", [-3, 2])
def test_bad_axis(axis: int) -> None:
    with pytest.raises(IndexError):
        tf.stack(
            [tf.Tensor([1])],
            axis,
        )


def test_invalid_inputs() -> None:
    x = tf.Tensor([1])

    bad: Any = 1

    with pytest.raises(ValueError):
        tf.stack([])

    with pytest.raises(TypeError):
        tf.stack([x, bad])

    with pytest.raises(ValueError):
        tf.stack([x, tf.Tensor(1)])

    with pytest.raises(TypeError):
        tf.stack([x, tf.Tensor([1.0])])

    with pytest.raises(TypeError):
        tf.stack([x], True)
