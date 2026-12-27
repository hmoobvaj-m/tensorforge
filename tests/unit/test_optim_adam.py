from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize(
    "options, error",
    [
        ({"lr": True}, TypeError),
        ({"lr": -1}, ValueError),
        ({"lr": 10**400}, ValueError),
        ({"eps": 0}, ValueError),
        ({"eps": np.nan}, ValueError),
        ({"weight_decay": np.inf}, ValueError),
        ({"betas": [0.9, 0.99]}, TypeError),
        ({"betas": (0.9,)}, TypeError),
        ({"betas": (1, 0.9)}, ValueError),
        ({"betas": (0.9, -0.1)}, ValueError),
    ],
)
def test_config(options: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        optim.Adam([nn.Parameter(1.0)], **options)


def test_bias_and_versions() -> None:
    p = nn.Parameter(3.0)
    opt = optim.Adam([p], lr=0.5, eps=2.0)

    assert opt.betas == (0.9, 0.999)
    assert opt.weight_decay == 0

    loss = p * 2

    loss.backward()
    loss.backward()

    opt.step()

    assert p.item() == pytest.approx(3 - 0.5 * 4 / 6)
    assert p.grad is not None and p.grad.item() == 4

    with pytest.raises(RuntimeError, match="changed after forward"):
        loss.backward()


def test_zero_lr() -> None:
    p = nn.Parameter(2.0)

    loss = p * p

    loss.backward()

    optim.Adam([p], lr=0).step()

    loss.backward()

    assert p.item() == 2
    assert p.grad is not None and p.grad.item() == 8


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e200])
def test_bad_gradient(bad: float) -> None:
    p = nn.Parameter(1.0)

    p.backward(Tensor(bad))

    with pytest.raises(FloatingPointError):
        optim.Adam([p]).step()

    assert p.item() == 1


def test_nonfinite_parameter() -> None:
    p = nn.Parameter(np.inf)

    p.backward(Tensor(1.0))

    with pytest.raises(FloatingPointError):
        optim.Adam([p]).step()


def test_rollback() -> None:
    p = nn.Parameter(2.0)
    control = nn.Parameter(2.0)

    q = nn.Parameter(65504.0, dtype=np.float16)

    opt = optim.Adam([p, q], lr=100)
    baseline = optim.Adam([control], lr=100)

    for param in (p, control):
        param.backward(Tensor(1.0))

    opt.step()
    baseline.step()

    opt.zero_grad()
    baseline.zero_grad()

    graph = p * p

    p.backward(Tensor(7.0))
    q.backward(Tensor(-1.0, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        opt.step()

    assert p.item() == control.item()
    assert q.item() == 65504
    assert p.grad is not None and p.grad.item() == 7

    graph.backward()

    opt.zero_grad()

    for param in (p, control):
        param.backward(Tensor(-0.5))

    opt.step()
    baseline.step()

    assert p.item() == control.item()


def test_half_and_frozen() -> None:
    p = nn.Parameter([1.0, 2.0], dtype=np.float16)
    frozen = nn.Parameter(3.0, requires_grad=False)

    p.backward(Tensor([40000.0, 0.0], dtype=np.float16))

    optim.Adam(
        [p, frozen],
        lr=0.25,
        betas=(0.0, 0.0),
    ).step()

    np.testing.assert_array_equal(
        p.numpy(),
        np.array([0.75, 2.0], dtype=np.float16),
        strict=True,
    )

    assert frozen.item() == 3
