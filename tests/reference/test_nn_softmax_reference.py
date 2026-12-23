import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((), 0),
        ((5,), -1),
        ((2, 3), 0),
        ((2, 4, 3, 5), -3),
        ((0, 3), 1),
        ((2, 0), 1),
        ((2, 1), 1),
    ],
)
@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_matches_torch(
    shape: tuple[int, ...],
    axis: int,
    log: bool,
    single: bool,
) -> None:
    rng = np.random.default_rng(733)

    dtype = np.float32 if single else np.float64

    data = np.asarray(
        rng.normal(size=shape),
        dtype=dtype,
    )

    seed = np.asarray(
        rng.normal(size=shape),
        dtype=dtype,
    )

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y = nn.LogSoftmax(axis)(x) if log else nn.Softmax(axis)(x)

    v = torch.log_softmax(t, dim=axis) if log else torch.softmax(t, dim=axis)

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    tol = 1e-6 if single else 1e-12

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
