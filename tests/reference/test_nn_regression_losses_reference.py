import numpy as np
import pytest
import tensorforge as tf
import torch
from tensorforge.nn.functional import Reduction


@pytest.mark.parametrize("name", ["MSELoss", "L1Loss"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_regression(
    name: str,
    reduction: Reduction,
    dtype: type[np.float32] | type[np.float64],
) -> None:
    a = np.array([[1, -2, 3], [0, 2, 1]], dtype=dtype)
    b = np.array([[0, -2, 4], [3, 0, 1]], dtype=dtype)

    x, y = (tf.Tensor(v, requires_grad=True) for v in (a, b))
    u, v = (torch.tensor(t, requires_grad=True) for t in (a, b))

    actual: tf.Tensor = getattr(tf.nn, name)(reduction=reduction)(x, y)
    expected: torch.Tensor = getattr(torch.nn, name)(reduction=reduction)(u, v)

    seed = np.arange(1, actual.size + 1, dtype=dtype).reshape(actual.shape)

    actual.backward(tf.Tensor(seed))
    expected.backward(torch.tensor(seed))

    for left, right in ((actual, expected), (x.grad, u.grad), (y.grad, v.grad)):
        assert left is not None and right is not None

        np.testing.assert_allclose(
            left.numpy(),
            right.detach().numpy(),
            rtol=1e-6,
            strict=True,
        )
