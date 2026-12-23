import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (7,),
        (2, 3, 4, 5),
        (0, 3),
    ],
)
@pytest.mark.parametrize("mode", ["none", "tanh", "silu"])
@pytest.mark.parametrize("single", [True, False])
def test_matches_torch(
    shape: tuple[int, ...],
    mode: str,
    single: bool,
) -> None:
    rng = np.random.default_rng(734)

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

    if mode == "silu":
        y = nn.SiLU()(x)
        v = torch.nn.functional.silu(t)

    else:
        y = nn.GELU("tanh" if mode == "tanh" else "none")(x)

        v = torch.nn.functional.gelu(
            t,
            approximate=mode,
        )

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    tol = 2e-6 if single else 1e-12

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
