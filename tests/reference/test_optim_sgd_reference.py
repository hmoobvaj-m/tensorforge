from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import nn, optim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("momentum", "nesterov"),
    [
        (0.0, False),
        (0.9, False),
        (0.9, True),
    ],
)
@pytest.mark.parametrize("decay", [0.0, 0.125])
def test_sgd_matches_torch(dtype: Any, momentum: float, nesterov: bool, decay: float) -> None:
    initial = np.array(
        [[-3.0, 0.5], [1.0, 4.0]],
        dtype=dtype,
    )

    p = nn.Parameter(initial)

    q = torch.nn.Parameter(
        torch.from_numpy(initial.copy()),
    )

    opt = optim.SGD([p], lr=0.03, momentum=momentum, nesterov=nesterov, weight_decay=decay)

    reference = torch.optim.SGD([q], lr=0.03, momentum=momentum, nesterov=nesterov, weight_decay=decay)

    tol = 1e-6 if dtype == np.float32 else 1e-12

    for _ in range(10):
        opt.zero_grad()
        reference.zero_grad(set_to_none=True)

        ((p - 2) ** 2).mean().backward()
        ((q - 2) ** 2).mean().backward()

        opt.step()
        reference.step()

        assert p.grad is not None
        assert q.grad is not None

        np.testing.assert_allclose(
            p.grad.numpy(),
            q.grad.numpy(),
            rtol=tol,
            atol=tol,
        )

        np.testing.assert_allclose(
            p.numpy(),
            q.detach().numpy(),
            rtol=tol,
            atol=tol,
        )
