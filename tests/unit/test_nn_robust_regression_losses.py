from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn
from tensorforge.nn import functional as F


@pytest.mark.parametrize("smooth", [True, False])
def test_boundaries(smooth: bool) -> None:
    x = tf.Tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], requires_grad=True)
    y = tf.Tensor(np.zeros(7))

    loss = nn.SmoothL1Loss("none", beta=2) if smooth else nn.HuberLoss("none", delta=2)
    factor = 0.5 if smooth else 1.0

    values = loss(x, y)

    np.testing.assert_array_equal(
        values.numpy(),
        factor * np.array([4, 2, 0.5, 0, 0.5, 2, 4]),
    )

    values.sum().backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        factor * np.array([-2, -2, -1, 0, 1, 2, 2]),
    )

    with tf.no_grad():
        assert not loss(x, y).requires_grad


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_threshold(bad: float) -> None:
    with pytest.raises(ValueError):
        nn.SmoothL1Loss(beta=bad)

    with pytest.raises(ValueError):
        nn.HuberLoss(delta=bad)


@pytest.mark.parametrize("bad", [True, "1", None])
def test_invalid_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        nn.HuberLoss(delta=bad)


def test_zero_threshold() -> None:
    x = tf.Tensor(-3.0, requires_grad=True)
    y = tf.Tensor(0.0)

    with pytest.raises(ValueError):
        F.huber_loss(x, y, delta=0)

    value = F.smooth_l1_loss(x, y, beta=0)

    assert value.item() == 3

    value.backward()

    assert x.grad is not None and x.grad.item() == -1


def test_large_residuals() -> None:
    x = tf.Tensor([1e200, -1e200], requires_grad=True)
    y = tf.Tensor([0.0, 0.0])

    with np.errstate(over="raise", invalid="raise"):
        a = F.smooth_l1_loss(x, y)
        b = F.huber_loss(x, y)

        assert a.item() == b.item() == 1e200

        (a + b).backward()

    assert x.grad is not None

    np.testing.assert_array_equal(x.grad.numpy(), [1, -1])


def test_empty() -> None:
    x = tf.Tensor(np.empty((0, 4), dtype=np.float32))

    assert nn.HuberLoss("none")(x, x).shape == x.shape
    assert nn.SmoothL1Loss("sum")(x, x).item() == 0

    with pytest.raises(ValueError):
        nn.HuberLoss()(x, x)
