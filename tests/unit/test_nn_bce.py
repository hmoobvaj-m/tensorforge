import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn
from tensorforge.nn import functional as F


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_probability(bad: float) -> None:
    x = tf.Tensor(0.5)

    with pytest.raises(ValueError):
        F.binary_cross_entropy(tf.Tensor(bad), x)

    with pytest.raises(ValueError):
        F.binary_cross_entropy(x, tf.Tensor(bad))

    with pytest.raises(ValueError):
        F.binary_cross_entropy_with_logits(x, tf.Tensor(bad))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_logit(bad: float) -> None:
    with pytest.raises(ValueError):
        nn.BCEWithLogitsLoss()(tf.Tensor(bad), tf.Tensor(0.0))


def test_extreme_logits() -> None:
    x = tf.Tensor([-1000.0, 1000.0, -1000.0, 1000.0, 0.0], requires_grad=True)
    y = tf.Tensor([1.0, 0.0, 0.0, 1.0, 1.0])

    with np.errstate(all="raise"):
        out = nn.BCEWithLogitsLoss("none")(x, y)
        out.sum().backward()

    np.testing.assert_allclose(
        out.numpy(),
        [1000.0, 1000.0, 0.0, 0.0, np.log(2.0)],
    )

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [-1, 1, 0, 0, -0.5],
    )


def test_probability_endpoints() -> None:
    x = tf.Tensor([0.0, 1.0, 0.0, 1.0], requires_grad=True)
    y = tf.Tensor([1.0, 0.0, 0.0, 1.0], requires_grad=True)

    with np.errstate(all="raise"):
        out = nn.BCELoss("none")(x, y)
        out.sum().backward()

    np.testing.assert_array_equal(
        out.numpy(),
        [100, 100, 0, 0],
    )

    assert x.grad is not None and y.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [-1e12, 1e12, 0, 0],
    )

    np.testing.assert_array_equal(
        y.grad.numpy(),
        [100, -100, 100, -100],
    )


@pytest.mark.parametrize("loss", [nn.BCELoss(), nn.BCEWithLogitsLoss()])
def test_contract(loss: nn.Module) -> None:
    x = tf.Tensor([0.25, 0.75], requires_grad=True)

    with tf.no_grad():
        assert not loss(x, x).requires_grad

    with pytest.raises(ValueError):
        loss(x, x.unsqueeze(1))

    with pytest.raises(TypeError):
        loss(x, tf.Tensor([0, 1]))

    empty = tf.Tensor(np.empty((0, 2)))

    with pytest.raises(ValueError):
        loss(empty, empty)

    assert loss.state_dict() == {}


def test_target_only() -> None:
    y = tf.Tensor(0.5, requires_grad=True)

    nn.BCEWithLogitsLoss()(tf.Tensor(-2.0), y).backward()

    assert y.grad is not None and y.grad.item() == 2.0
