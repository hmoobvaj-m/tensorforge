from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("decay", [0.0, 0.125])
@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.5, 0.8)])
@pytest.mark.parametrize(
    "decoupled",
    [False, True],
    ids=["adam", "adamw"],
)
def test_adam_reference(
    decoupled: bool,
    dtype: Any,
    decay: float,
    betas: tuple[float, float],
) -> None:
    data = np.array([1.0, -2.0], dtype=dtype)

    params = [nn.Parameter(data), nn.Parameter(data)]
    refs = [torch.nn.Parameter(torch.tensor(data)) for _ in params]

    optimizer = optim.AdamW if decoupled else optim.Adam
    reference = torch.optim.AdamW if decoupled else torch.optim.Adam

    opt = optimizer(
        params,
        lr=0.03,
        betas=betas,
        weight_decay=decay,
    )

    ref = reference(
        refs,
        lr=0.03,
        betas=betas,
        weight_decay=decay,
        foreach=False,
    )

    tol = 2e-6 if dtype == np.float32 else 1e-12

    for pair in [(2, None), (0, 1), (None, -3), (-1, 0), (4, 2)] * 3:
        opt.zero_grad()
        ref.zero_grad(set_to_none=True)

        for p, q, value in zip(params, refs, pair, strict=True):
            if value is not None:
                g = np.array([value, -2 * value], dtype=dtype)

                p.backward(Tensor(g))

                q.grad = torch.tensor(g)

        opt.step()
        ref.step()

        for p, q in zip(params, refs, strict=True):
            np.testing.assert_allclose(
                p.numpy(),
                q.detach().numpy(),
                atol=tol,
                rtol=tol,
            )
