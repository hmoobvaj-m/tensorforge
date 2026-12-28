"""Compare full clipped training trajectories with PyTorch."""

from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("mode", ["norm", "value"])
@pytest.mark.parametrize(
    "kind",
    ["sgd", "momentum", "nesterov", "adam", "adamw"],
)
def test_trajectory(mode: str, kind: str) -> None:
    a = nn.Linear(
        2,
        1,
        dtype=np.float64,
        generator=np.random.default_rng(42),
    )

    b = torch.nn.Linear(
        2,
        1,
        dtype=torch.float64,
    )

    with torch.no_grad():
        for p, q in zip(
            a.parameters(),
            b.parameters(),
            strict=True,
        ):
            q.copy_(torch.tensor(p.numpy()))

    options: dict[str, Any] = dict(
        lr=0.03,
        weight_decay=0.02,
    )

    name = {
        "adam": "Adam",
        "adamw": "AdamW",
    }.get(kind, "SGD")

    if kind in ("momentum", "nesterov"):
        options.update(
            momentum=0.8,
            nesterov=kind == "nesterov",
        )

    left = getattr(optim, name)(
        a.parameters(),
        **options,
    )

    right = getattr(torch.optim, name)(
        b.parameters(),
        foreach=False,
        **options,
    )

    x = np.array(
        [
            [1.0, 2.0],
            [-2.0, 1.0],
            [3.0, -1.0],
        ]
    )

    y = np.array([[3.0], [-4.0], [1.0]])

    for _ in range(12):
        left.zero_grad()

        right.zero_grad(set_to_none=True)

        loss = nn.MSELoss()(
            a(Tensor(x)),
            Tensor(y),
        )

        ref = torch.nn.functional.mse_loss(
            b(torch.tensor(x)),
            torch.tensor(y),
        )

        assert loss.item() == pytest.approx(
            ref.item(),
            rel=1e-11,
            abs=1e-12,
        )

        loss.backward(retain_graph=False)
        ref.backward()

        if mode == "norm":
            norm = nn.utils.clip_grad_norm_(
                a.parameters(),
                0.5,
            )

            expected = torch.nn.utils.clip_grad_norm_(
                b.parameters(),
                0.5,
                foreach=False,
            )

            assert norm == pytest.approx(
                expected.item(),
                rel=1e-11,
            )

        else:
            nn.utils.clip_grad_value_(
                a.parameters(),
                0.5,
            )

            torch.nn.utils.clip_grad_value_(
                b.parameters(),
                0.5,
                foreach=False,
            )

        left.step()
        right.step()

        for p, q in zip(
            a.parameters(),
            b.parameters(),
            strict=True,
        ):
            assert p.grad is not None
            assert q.grad is not None

            np.testing.assert_allclose(
                p.grad.numpy(),
                q.grad.numpy(),
                rtol=1e-11,
                atol=1e-12,
            )

            np.testing.assert_allclose(
                p.numpy(),
                q.detach().numpy(),
                rtol=1e-11,
                atol=1e-12,
            )
