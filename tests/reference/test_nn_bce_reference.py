import numpy as np
import pytest
import tensorforge as tf
import torch
from tensorforge.nn.functional import Reduction


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bce(
    logits: bool,
    reduction: Reduction,
    dtype: type[np.float32] | type[np.float64],
) -> None:
    a = np.array(
        [[-2.0, 0.0], [1.0, 3.0]] if logits else [[0.1, 0.5], [0.75, 0.95]],
        dtype=dtype,
    )

    b = np.array(
        [[1.0, 0.25], [0.0, 0.8]],
        dtype=dtype,
    )

    x, y = (tf.Tensor(t, requires_grad=True) for t in (a, b))
    u, v = (torch.tensor(t, requires_grad=True) for t in (a, b))

    ours = tf.nn.BCEWithLogitsLoss if logits else tf.nn.BCELoss
    theirs = torch.nn.BCEWithLogitsLoss if logits else torch.nn.BCELoss

    actual = ours(reduction=reduction)(x, y)
    expected = theirs(reduction=reduction)(u, v)

    seed = np.arange(
        1,
        actual.size + 1,
        dtype=dtype,
    ).reshape(actual.shape)

    actual.backward(tf.Tensor(seed))
    expected.backward(torch.tensor(seed))

    for left, right in ((actual, expected), (x.grad, u.grad), (y.grad, v.grad)):
        assert left is not None and right is not None

        np.testing.assert_allclose(
            left.numpy(),
            right.detach().numpy(),
            rtol=2e-6,
            atol=1e-7,
            strict=True,
        )
