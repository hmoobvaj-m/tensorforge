import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "shape",
    [(), (7,), (2, 3, 4, 5), (0, 3)],
)
@pytest.mark.parametrize("sigmoid", [True, False])
@pytest.mark.parametrize("single", [True, False])
def test_forward_backward(
    shape: tuple[int, ...],
    sigmoid: bool,
    single: bool,
) -> None:
    rng = np.random.default_rng(732)

    dtype = np.float32 if single else np.float64

    data = np.asarray(
        rng.uniform(-5, 5, size=shape),
        dtype=dtype,
    )

    seed = np.asarray(
        rng.normal(size=shape),
        dtype=dtype,
    )

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y = nn.Sigmoid()(x) if sigmoid else nn.Tanh()(x)

    v = torch.sigmoid(t) if sigmoid else torch.tanh(t)

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    tol = 5e-7 if single else 1e-12

    np.testing.assert_allclose(
        y.numpy(),
        v.detach().numpy(),
        atol=tol,
        rtol=tol,
        strict=True,
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        t.grad.numpy(),
        atol=tol,
        rtol=tol,
        strict=True,
    )
