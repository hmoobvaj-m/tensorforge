from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn
from tensorforge.nn import functional as F


def test_abs_subgradient() -> None:
    x = tf.Tensor([-2.0, -0.0, 0.0, 3.0], requires_grad=True)

    np.testing.assert_array_equal(x.abs().numpy(), [2, 0, 0, 3])

    abs(x).backward(tf.Tensor([2.0, 4.0, -5.0, -3.0]))

    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), [-2, 0, 0, -3])

    with tf.no_grad():
        assert not abs(x).requires_grad

    with pytest.raises(TypeError):
        abs(tf.Tensor([1]))


@pytest.mark.parametrize("cls,expected", [(nn.MSELoss, 5.0), (nn.L1Loss, 1.5)])
def test_module(cls: type[nn.MSELoss | nn.L1Loss], expected: float) -> None:
    x = tf.Tensor([[2.0, -4.0], [0.0, 0.0]])
    y = tf.Tensor(np.zeros((2, 2)))

    loss = cls()

    assert loss.state_dict() == {}
    assert loss.eval()(x, y).item() == expected
    assert cls("sum")(x, y).item() == 4 * expected
    assert cls("none")(x, y).shape == x.shape

    invalid: Any = "batchmean"

    with pytest.raises(ValueError):
        cls(invalid)


def test_validation() -> None:
    x = tf.Tensor([1.0, 2.0])
    bad: Any = [1, 2]

    with pytest.raises(TypeError):
        F.l1_loss(x, bad)

    with pytest.raises(ValueError, match="shape"):
        F.mse_loss(x.unsqueeze(1), x)

    with pytest.raises(TypeError):
        F.l1_loss(x, tf.Tensor([1, 2], dtype=np.float32))

    integers = tf.Tensor([1, 2])

    with pytest.raises(TypeError):
        F.mse_loss(integers, integers)

    with pytest.raises(ValueError):
        F.mse_loss(x, x, bad)


def test_empty() -> None:
    x = tf.Tensor(np.empty((0, 3)), requires_grad=True)
    y = tf.Tensor(np.empty((0, 3)))

    assert F.l1_loss(x, y, "none").shape == (0, 3)

    total = F.mse_loss(x, y, "sum")

    assert total.item() == 0

    total.backward()

    assert x.grad is not None and x.grad.shape == x.shape

    with pytest.raises(ValueError, match="empty"):
        F.l1_loss(x, y)


def test_shared_prediction() -> None:
    x = tf.Tensor(2.0, requires_grad=True)
    y = tf.Tensor(-1.0)

    (nn.MSELoss()(x, y) + nn.L1Loss()(x, y)).backward()

    assert x.grad is not None and x.grad.item() == 7
