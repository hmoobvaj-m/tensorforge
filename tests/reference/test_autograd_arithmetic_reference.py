import operator
from collections.abc import Callable

import numpy as np
import pytest
import torch
from numpy.typing import DTypeLike
from tensorforge import Tensor


@pytest.mark.parametrize("op", [operator.sub, operator.truediv, operator.pow])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [((), ()), ((2, 1), (3,)), ((2, 1, 3), (1, 4, 1)), ((0, 3), (3,))],
)
def test_binary_gradients_match_pytorch(
    op: Callable[..., object], dtype: DTypeLike, left_shape: tuple[int, ...], right_shape: tuple[int, ...]
) -> None:
    rng = np.random.default_rng(42)

    a = rng.uniform(0.5, 2.0, size=left_shape).astype(dtype)
    b = rng.uniform(0.5, 2.0, size=right_shape).astype(dtype)

    x, w = Tensor(a, requires_grad=True), Tensor(b, requires_grad=True)
    tx, tw = torch.tensor(a, requires_grad=True), torch.tensor(b, requires_grad=True)

    actual, expected = op(x, w), op(tx, tw)

    assert isinstance(actual, Tensor) and isinstance(expected, torch.Tensor)

    seed = rng.normal(size=actual.shape).astype(dtype)

    actual.backward(Tensor(seed))
    expected.backward(torch.tensor(seed))

    gx, gw = x.grad, w.grad

    assert gx is not None and gw is not None
    assert tx.grad is not None and tw.grad is not None

    assert gx.shape == a.shape and gw.shape == b.shape
    assert gx.dtype == a.dtype and gw.dtype == b.dtype

    np.testing.assert_allclose(actual.numpy(), expected.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gx.numpy(), tx.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gw.numpy(), tw.grad.numpy(), rtol=1e-5, atol=1e-6)
