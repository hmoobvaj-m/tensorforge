import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


def test_defaults() -> None:
    opt = optim.AdamW([nn.Parameter(2.0)])

    assert opt.lr == 0.001
    assert opt.betas == (0.9, 0.999)
    assert opt.eps == 1e-8
    assert opt.weight_decay == 0.01


@pytest.mark.parametrize("decay", [-1.0, np.inf, np.nan])
def test_invalid_decay(decay: float) -> None:
    with pytest.raises(ValueError):
        optim.AdamW(
            [nn.Parameter(1.0)],
            weight_decay=decay,
        )


def test_decay_precedes_update() -> None:
    p = nn.Parameter(8.0)

    opt = optim.AdamW(
        [p],
        lr=0.25,
        weight_decay=0.5,
        eps=2.0,
    )

    p.backward(Tensor(2.0))

    opt.step()

    assert p.item() == pytest.approx(6.875)
    assert p.grad is not None
    assert p.grad.item() == 2


def test_missing_zero_and_frozen() -> None:
    p = nn.Parameter(8.0)

    frozen = nn.Parameter(
        4.0,
        requires_grad=False,
    )

    opt = optim.AdamW(
        [p, frozen],
        lr=0.25,
        weight_decay=0.5,
    )

    opt.step()

    assert p.item() == 8

    p.backward(Tensor(0.0))

    opt.step()

    assert p.item() == 7
    assert frozen.item() == 4

    opt.zero_grad()

    opt.step()

    assert p.item() == 7


def test_decay_does_not_enter_moments() -> None:
    p = nn.Parameter(8.0)
    q = nn.Parameter(8.0)

    opt = optim.AdamW(
        [p],
        lr=0.25,
        weight_decay=0.5,
    )

    control = optim.Adam(
        [q],
        lr=0.25,
    )

    for value in (0.0, 2.0, -1.0, 0.0, 3.0):
        opt.zero_grad()
        control.zero_grad()

        p.backward(Tensor(value))
        q.backward(Tensor(value))

        before = p.item()
        other = q.item()

        opt.step()
        control.step()

        assert p.item() == pytest.approx(
            0.875 * before + (q.item() - other),
            abs=1e-12,
        )


def test_rollback_after_decay_overflow() -> None:
    p = nn.Parameter(2.0)
    control = nn.Parameter(2.0)

    q = nn.Parameter(
        40000.0,
        dtype=np.float16,
    )

    opt = optim.AdamW(
        [p, q],
        lr=1.0,
        weight_decay=3.0,
    )

    baseline = optim.AdamW(
        [control],
        lr=1.0,
        weight_decay=3.0,
    )

    for param in (p, control):
        param.backward(Tensor(1.0))

    opt.step()
    baseline.step()

    opt.zero_grad()
    baseline.zero_grad()

    graph = p * p

    p.backward(Tensor(7.0))

    q.backward(Tensor(0.0, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        opt.step()

    assert p.item() == control.item()
    assert q.item() == 40000

    assert p.grad is not None
    assert p.grad.item() == 7

    graph.backward()

    opt.zero_grad()

    for param in (p, control):
        param.backward(Tensor(-0.5))

    opt.step()
    baseline.step()

    assert p.item() == control.item()
