import numpy as np
import pytest
from tensorforge import Tensor


def test_linear_regression() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    w = Tensor([[0.5], [0.25]], requires_grad=True)
    b = Tensor([0.1], requires_grad=True)
    target = Tensor([[3.0], [7.0]])

    loss = ((x @ w + b - target) ** 2).mean()
    loss.backward()

    assert loss.item() == pytest.approx(11.485)
    assert w.grad is not None and b.grad is not None

    np.testing.assert_allclose(w.grad.numpy(), [[-15.1], [-21.4]])
    np.testing.assert_allclose(b.grad.numpy(), [-6.3])

    assert x.grad is None


def test_shared_matrix() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    loss = x.matmul(x).sum()

    for n in (1, 2):
        loss.backward()

        assert x.grad is not None

        np.testing.assert_array_equal(
            x.grad.numpy(),
            n * np.array([[7, 11], [9, 13]]),
        )


def test_empty_mean() -> None:
    x = Tensor(np.empty((2, 0)), requires_grad=True)

    with pytest.warns(RuntimeWarning):
        y = x.mean(axis=1)

    y.sum().backward()

    assert x.grad is not None and x.grad.shape == x.shape


def test_nan_and_ties() -> None:
    x = Tensor(
        [[2.0, 2.0, 1.0], [1.0, np.nan, 2.0]],
        requires_grad=True,
    )

    x.max(axis=1).backward(Tensor([6.0, 4.0]))

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [[3.0, 3.0, 0.0], [np.nan] * 3],
    )


@pytest.mark.parametrize("op", ["sum", "mean", "max", "min"])
def test_empty_axes(op: str) -> None:
    x = Tensor([2.0, 3.0], requires_grad=True)

    getattr(x, op)(axis=()).backward(Tensor([1.0, 4.0]))

    assert x.grad is not None

    np.testing.assert_array_equal(x.grad.numpy(), [1.0, 4.0])
