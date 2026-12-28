from collections.abc import Callable

import numpy as np
import tensorforge as tf
from numpy.typing import NDArray


def check_grad(
    fn: Callable[..., tf.Tensor],
    *values: NDArray[np.float64],
) -> None:
    """Compare each input derivative of a smooth scalar objective."""
    args = [tf.Tensor(v, requires_grad=True) for v in values]

    loss = fn(*args)

    assert loss.shape == () and np.isfinite(loss.item())

    loss.backward(retain_graph=False)

    work = [v.copy() for v in values]

    def evaluate() -> float:
        with tf.no_grad():
            return float(fn(*(tf.Tensor(v) for v in work)).item())

    for arg, data in zip(args, work, strict=True):
        numeric = np.empty_like(data)

        for pos in np.ndindex(data.shape):
            base = data[pos]
            h = 1e-5 * max(1.0, abs(float(base)))

            data[pos] = base + h
            plus = evaluate()

            data[pos] = base - h
            minus = evaluate()

            data[pos] = base

            numeric[pos] = (plus - minus) / (2 * h)

        assert arg.grad is not None

        actual = arg.grad.numpy()

        assert np.isfinite(actual).all() and np.isfinite(numeric).all()

        np.testing.assert_allclose(
            actual,
            numeric,
            rtol=1e-5,
            atol=1e-7,
            strict=True,
        )


def test_regression_gradcheck() -> None:
    def objective(
        x: tf.Tensor,
        w: tf.Tensor,
        b: tf.Tensor,
    ) -> tf.Tensor:
        return ((x @ w + b - 2.0) ** 2).mean()

    rng = np.random.default_rng(55)

    check_grad(
        objective,
        rng.normal(size=(3, 2)),
        rng.normal(size=(2, 4)),
        rng.normal(size=(4,)),
    )


def test_batched_gradcheck() -> None:
    def objective(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
        z = (a @ b).transpose(1, 0, 2, 3)

        return (z**2).mean() + z.max(axis=-1).sum() - z.min(axis=2).mean()

    rng = np.random.default_rng(54)

    check_grad(
        objective,
        rng.normal(size=(2, 1, 3, 4)),
        rng.normal(size=(1, 5, 4, 2)),
    )


def test_shared_scalar_gradcheck() -> None:
    check_grad(lambda x: (x * x + 1.0) / x, np.array(1.7))


def test_rectifier_gradcheck() -> None:
    x = np.array([-2.0, -0.3, 0.5, 4.0])
    check_grad(lambda t: t.relu().sum(), x)
    check_grad(lambda t: t.leaky_relu(0.2).sum(), x)


def test_sigmoid_tanh_gradcheck() -> None:
    x = np.array([-3.0, -0.2, 0.0, 0.7, 2.0])

    check_grad(lambda t: t.sigmoid().sum(), x)
    check_grad(lambda t: t.tanh().sum(), x)
    check_grad(lambda t: (t.sigmoid() * t.tanh()).sum(), x)


def test_softmax_gradcheck() -> None:
    x = np.array(
        [
            [0.1, 0.2, -0.4],
            [1.0, -2.0, 1.0],
        ]
    )

    w = tf.Tensor(
        [
            [1.0, -2.0, 3.0],
            [-4.0, 0.5, 2.0],
        ]
    )

    check_grad(lambda t: (t.softmax(1) * w).sum(), x)
    check_grad(lambda t: (t.log_softmax(0) * w).sum(), x)


def test_gelu_silu_gradcheck() -> None:
    x = np.array([-3.0, -1.0, 0.0, 0.4, 2.0])

    check_grad(lambda t: t.gelu().sum(), x)
    check_grad(lambda t: t.gelu("tanh").sum(), x)
    check_grad(lambda t: t.silu().sum(), x)


def test_regression_losses_gradcheck() -> None:
    x = np.array([[1.0, -2.0], [0.25, 4.0]])
    y = np.array([[0.5, 1.0], [2.0, -1.0]])

    check_grad(tf.nn.functional.mse_loss, x, y)
    check_grad(tf.nn.functional.l1_loss, x, y)


def test_robust_losses_gradcheck() -> None:
    x = np.array([-3.0, -0.25, 0.0, 0.25, 3.0])
    y = np.zeros_like(x)

    check_grad(tf.nn.SmoothL1Loss(beta=0.5), x, y)
    check_grad(tf.nn.HuberLoss(delta=2.0), x, y)


def test_bce_gradcheck() -> None:
    y = np.array([0.25, 0.5, 0.8])

    check_grad(tf.nn.BCELoss(), np.array([0.1, 0.6, 0.95]), y)
    check_grad(tf.nn.BCEWithLogitsLoss(), np.array([-3.0, 0.0, 2.0]), y)


def test_nll_gradcheck() -> None:
    x = np.array(
        [
            [1.0, -1.0, 2.0],
            [0.0, 1.0, 2.0],
            [2.0, 0.0, -1.0],
        ]
    )

    y = tf.Tensor([2, -100, 0])

    check_grad(
        lambda t: tf.nn.functional.nll_loss(t.log_softmax(1), y),
        x,
    )


def test_cross_entropy_gradcheck() -> None:
    x = np.random.default_rng(42).normal(size=(2, 3, 2, 2))

    y = tf.Tensor(
        [
            [[0, 1], [2, 255]],
            [[2, 0], [1, 1]],
        ]
    )

    check_grad(
        lambda t: tf.nn.functional.cross_entropy(t, y, ignore_index=255),
        x,
    )


def test_indexing_gradcheck() -> None:
    check_grad(
        lambda x: (x[::-1, None, 1::2] ** 2).sum() + x[0, 1] * 3,
        np.arange(12, dtype=np.float64).reshape(3, 4) / 5,
    )


def test_stack_gradcheck() -> None:
    check_grad(
        lambda a, b: (tf.stack([a, b, a], axis=-2) ** 2).sum(),
        np.arange(6, dtype=np.float64).reshape(2, 3) / 5,
        np.ones((2, 3), dtype=np.float64),
    )
