from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "dtype,tol",
    [
        (np.float16, 0.002),
        (np.float32, 1e-6),
        (np.float64, 1e-12),
    ],
)
@pytest.mark.parametrize("mode", ["norm", "value"])
def test_clip(
    dtype: Any,
    tol: float,
    mode: str,
) -> None:
    params = []
    refs = []

    for values in (
        [3.0, -4.0],
        [[2.0, 0.5], [-1.0, 0.0]],
    ):
        g = np.array(values, dtype=dtype)

        p = nn.Parameter(np.zeros_like(g))
        p.backward(Tensor(g))

        q = torch.nn.Parameter(torch.zeros_like(torch.tensor(g)))

        q.grad = torch.tensor(g)

        params.append(p)
        refs.append(q)

    if mode == "norm":
        total = nn.utils.clip_grad_norm_(params, 1.5)

        expected = torch.nn.utils.clip_grad_norm_(
            refs,
            1.5,
            foreach=False,
        )

        assert total == pytest.approx(
            expected.item(),
            rel=tol,
        )

    else:
        nn.utils.clip_grad_value_(params, 1.5)

        torch.nn.utils.clip_grad_value_(
            refs,
            1.5,
            foreach=False,
        )

    for p, q in zip(params, refs, strict=True):
        assert p.grad is not None
        assert q.grad is not None

        assert p.grad.dtype == p.dtype

        np.testing.assert_allclose(
            p.grad.numpy(),
            q.grad.numpy(),
            rtol=tol,
            atol=tol,
        )
