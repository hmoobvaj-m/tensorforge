import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize("shape", [(), (5,), (2, 3, 4, 5), (0, 3)])
@pytest.mark.parametrize("slope", [None, 0.01, 0.2])
def test_matches_torch(shape: tuple[int, ...], slope: float | None) -> None:
    rng = np.random.default_rng(73)

    data = np.asarray(rng.normal(size=shape))
    data.flat[:1] = 0

    seed = np.asarray(rng.normal(size=shape))

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y = nn.ReLU()(x) if slope is None else nn.LeakyReLU(slope)(x)

    v = torch.relu(t) if slope is None else torch.nn.functional.leaky_relu(t, slope)

    np.testing.assert_allclose(
        y.numpy(),
        v.detach().numpy(),
        rtol=1e-12,
    )

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    np.testing.assert_allclose(
        x.grad.numpy(),
        t.grad.numpy(),
        rtol=1e-12,
    )
