from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn


def test_ignore_and_mean() -> None:
    x = tf.Tensor(
        np.log([[0.2, 0.8], [0.5, 0.5], [0.4, 0.6]]),
        requires_grad=True,
    )

    y = tf.Tensor([1, 255, 0], dtype=np.uint8)

    loss = nn.NLLLoss(ignore_index=255)

    out = loss(x, y)

    np.testing.assert_allclose(
        out.item(),
        -np.log(0.8 * 0.4) / 2,
    )

    out.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [[0, -0.5], [0, 0], [-0.5, 0]],
    )

    with tf.no_grad():
        assert not loss(x, y).requires_grad


@pytest.mark.parametrize("n", [0, 3])
def test_no_valid_labels(n: int) -> None:
    x = tf.Tensor(np.zeros((n, 2)), requires_grad=True)
    y = tf.Tensor(np.full(n, -100, dtype=np.int64))

    with pytest.raises(ValueError, match="valid"):
        nn.NLLLoss()(x, y)

    assert nn.NLLLoss("none")(x, y).shape == (n,)

    total = nn.NLLLoss("sum")(x, y)

    assert total.item() == 0

    total.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.zeros((n, 2)),
    )


@pytest.mark.parametrize("label", [-1, 2, 3])
def test_bounds(label: int) -> None:
    with pytest.raises(ValueError, match="range"):
        nn.NLLLoss()(
            tf.Tensor([-1.0, -2.0]),
            tf.Tensor(label),
        )


@pytest.mark.parametrize("bad", [True, 1.5, None])
def test_ignore_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        nn.NLLLoss(ignore_index=bad)


def test_contract() -> None:
    loss = nn.NLLLoss()

    x = tf.Tensor([[-1.0, -2.0]])

    with pytest.raises(TypeError):
        loss(x, [0])

    with pytest.raises(TypeError):
        loss(x, tf.Tensor([1.0]))

    with pytest.raises(TypeError):
        loss(x, tf.Tensor([True]))

    with pytest.raises(TypeError):
        loss(tf.Tensor([1]), tf.Tensor(0))

    with pytest.raises(ValueError):
        loss(tf.Tensor(0.0), tf.Tensor(0))

    with pytest.raises(ValueError):
        loss(tf.Tensor(np.empty((1, 0))), tf.Tensor([0]))

    with pytest.raises(ValueError):
        loss(x, tf.Tensor([[0]]))


def test_large_half_mean() -> None:
    x = tf.Tensor(
        np.full((70000, 2), -2.0, dtype=np.float16),
        requires_grad=True,
    )

    y = tf.Tensor(np.zeros(70000, dtype=np.int32))

    with np.errstate(over="raise"):
        out = nn.NLLLoss()(x, y)
        out.backward()

    assert out.item() == 2 and out.dtype == x.dtype

    assert x.grad is not None
    assert np.count_nonzero(x.grad.numpy()) == 70000
