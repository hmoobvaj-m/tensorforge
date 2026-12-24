import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_residual_stack(depth: int) -> None:
    layers = nn.ModuleList(nn.Tanh() for _ in range(depth))

    reference = torch.nn.ModuleList(torch.nn.Tanh() for _ in range(depth))

    rng = np.random.default_rng(742)

    data = rng.normal(size=(2, 4, 3))
    seed = rng.normal(size=data.shape)

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y, v = x, t

    for layer, other in zip(
        layers,
        reference,
        strict=True,
    ):
        y = y + layer(y)
        v = v + other(v)

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    np.testing.assert_allclose(
        y.numpy(),
        v.detach().numpy(),
        atol=1e-12,
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        t.grad.numpy(),
        atol=1e-12,
        rtol=1e-12,
    )


def test_mutations() -> None:
    layers = nn.ModuleList(
        [
            nn.ReLU(),
            nn.Tanh(),
        ]
    )

    ref = torch.nn.ModuleList(
        [
            torch.nn.ReLU(),
            torch.nn.Tanh(),
        ]
    )

    layers.append(nn.Sigmoid())
    ref.append(torch.nn.Sigmoid())

    layers[-1] = nn.SiLU()
    ref[-1] = torch.nn.SiLU()

    del layers[0]
    del ref[0]

    assert [type(m).__name__ for m in layers] == [type(m).__name__ for m in ref]
