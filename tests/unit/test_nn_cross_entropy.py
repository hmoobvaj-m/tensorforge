import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn
from tensorforge.nn import functional as F


def test_uniform_and_mask() -> None:
    x = tf.Tensor(
        np.zeros((1, 3, 2, 2)),
        requires_grad=True,
    )

    y = tf.Tensor(
        [[[0, 1], [2, 255]]],
        dtype=np.uint8,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=255)

    loss = criterion(x, y)

    np.testing.assert_allclose(loss.item(), np.log(3))

    loss.backward()

    assert x.grad is not None

    expected = (
        np.array(
            [
                [
                    [[-2, 1], [1, 0]],
                    [[1, -2], [1, 0]],
                    [[1, 1], [-2, 0]],
                ]
            ]
        )
        / 9
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        expected,
        atol=1e-15,
    )

    with tf.no_grad():
        assert not criterion.eval()(x, y).requires_grad

    assert criterion.state_dict() == {}


def test_shift_invariance() -> None:
    data = np.array(
        [
            [3.0, 0.0, -2.0],
            [0.0, -2.0, 1.0],
        ]
    )

    x = tf.Tensor(data, requires_grad=True)

    z = tf.Tensor(
        data + np.array([[1e6], [-1e6]]),
        requires_grad=True,
    )

    y = tf.Tensor([0, 2])

    a = F.cross_entropy(x, y)
    b = F.cross_entropy(z, y)

    a.backward()
    b.backward()

    assert x.grad is not None and z.grad is not None

    np.testing.assert_allclose(a.item(), b.item())

    np.testing.assert_allclose(
        x.grad.numpy(),
        z.grad.numpy(),
    )

    np.testing.assert_allclose(
        x.grad.numpy().sum(axis=1),
        0,
        atol=1e-15,
    )


def test_extreme_logits() -> None:
    x = tf.Tensor(
        [1000.0, 0.0, -1000.0],
        requires_grad=True,
    )

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):
        loss = F.cross_entropy(x, tf.Tensor(2))
        loss.backward()

    assert loss.item() == 2000

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [1, 0, -1],
    )


@pytest.mark.parametrize("n", [0, 3])
def test_no_valid_targets(n: int) -> None:
    x = tf.Tensor(
        np.zeros((n, 4)),
        requires_grad=True,
    )

    y = tf.Tensor(
        np.full(n, -100, dtype=np.int64),
    )

    with pytest.raises(ValueError, match="valid"):
        F.cross_entropy(x, y)

    assert F.cross_entropy(x, y, "none").shape == (n,)

    total = F.cross_entropy(x, y, "sum")

    assert total.item() == 0

    total.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.zeros((n, 4)),
    )


def test_contract() -> None:
    x = tf.Tensor([[0.0, 1.0]])

    with pytest.raises(TypeError):
        F.cross_entropy(x, tf.Tensor([0.0]))

    with pytest.raises(ValueError):
        F.cross_entropy(x, tf.Tensor([[0]]))

    with pytest.raises(ValueError):
        F.cross_entropy(x, tf.Tensor([2]))
