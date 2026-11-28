import numpy as np
import pytest
import torch
from numpy.typing import DTypeLike
from tensorforge import Tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("left_shape", "right_shape"), [((), ()), ((2, 1), (3,)), ((2, 1, 3), (1, 4, 1)), ((0, 3), (3,))]
)
def test_graph_matches_pytorch(
    left_shape: tuple[int, ...], right_shape: tuple[int, ...], dtype: DTypeLike
) -> None:
    rng = np.random.default_rng(42)

    a = rng.normal(size=left_shape).astype(dtype)
    b = rng.normal(size=right_shape).astype(dtype)

    x, w = Tensor(a, requires_grad=True), Tensor(b, requires_grad=True)
    tx, tw = torch.tensor(a, requires_grad=True), torch.tensor(b, requires_grad=True)

    product = x * w
    assert isinstance(product, Tensor)

    z = product + x
    assert isinstance(z, Tensor)

    square = z * z
    assert isinstance(square, Tensor)

    loss = square + z
    assert isinstance(loss, Tensor)

    reference = tx * tw + tx
    reference = reference * reference + reference

    seed = rng.normal(size=loss.shape).astype(dtype)

    loss.backward(Tensor(seed))
    reference.backward(torch.tensor(seed))

    gx, gw = x.grad, w.grad

    assert gx is not None and gw is not None
    assert tx.grad is not None and tw.grad is not None

    np.testing.assert_allclose(loss.numpy(), reference.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gx.numpy(), tx.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gw.numpy(), tw.grad.numpy(), rtol=1e-5, atol=1e-6)
