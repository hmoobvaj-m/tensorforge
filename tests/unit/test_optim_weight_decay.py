from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("bad", [True, None, "0.1", np.array([0.1])])
def test_type(bad: Any) -> None:
    with pytest.raises(TypeError, match="weight_decay"):
        optim.SGD([nn.Parameter(1.0)], 0.1, weight_decay=bad)


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf, -np.inf])
def test_range(bad: float) -> None:
    with pytest.raises(ValueError, match="weight_decay"):
        optim.SGD([nn.Parameter(1.0)], 0.1, weight_decay=bad)


def test_shrinkage_and_selection() -> None:
    active = nn.Parameter(8.0)
    unused = nn.Parameter(8.0)
    frozen = nn.Parameter(8.0, requires_grad=False)

    opt = optim.SGD(
        [active, unused, frozen],
        0.25,
        weight_decay=0.5,
    )

    assert opt.weight_decay == 0.5

    for step in range(1, 6):
        opt.zero_grad()

        active.backward(Tensor(0.0))

        opt.step()

        assert active.item() == 8 * 0.875**step
        assert unused.item() == frozen.item() == 8
        assert active.grad is not None and active.grad.item() == 0


@pytest.mark.parametrize(
    ("mu", "nag"),
    [
        (0.0, False),
        (0.9, False),
        (0.9, True),
    ],
)
def test_explicit_l2(mu: float, nag: bool) -> None:
    a = nn.Parameter([3.0, -2.0])
    b = nn.Parameter(a.numpy())

    opt = optim.SGD(
        [a],
        0.05,
        momentum=mu,
        nesterov=nag,
        weight_decay=0.25,
    )

    other = optim.SGD(
        [b],
        0.05,
        momentum=mu,
        nesterov=nag,
    )

    for _ in range(12):
        opt.zero_grad()
        other.zero_grad()

        for target in (1.0, -0.5):
            ((a - target) ** 2).mean().backward()
            ((b - target) ** 2).mean().backward()

        (0.125 * (b * b).sum()).backward()

        assert a.grad is not None

        raw = a.grad.numpy()

        opt.step()
        other.step()

        np.testing.assert_array_equal(
            a.grad.numpy(),
            raw,
        )

        np.testing.assert_allclose(
            a.numpy(),
            b.numpy(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_half_intermediate() -> None:
    p = nn.Parameter(40000.0, dtype=np.float16)

    p.backward(Tensor(0.0, dtype=np.float16))

    optim.SGD(
        [p],
        0.25,
        weight_decay=2.0,
    ).step()

    assert p.item() == 20000
    assert p.dtype == np.float16


def test_rollback() -> None:
    a = nn.Parameter(4.0)
    b = nn.Parameter(40000.0, dtype=np.float16)

    opt = optim.SGD(
        [a, b],
        1.0,
        momentum=0.5,
        nesterov=True,
        weight_decay=2.0,
    )

    a.backward(Tensor(-6.0))

    opt.step()
    opt.zero_grad()

    graph = a * a

    a.backward(Tensor(5.0))
    b.backward(Tensor(0.0, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        opt.step()

    assert a.item() == 1
    assert b.item() == 40000

    assert a.grad is not None and a.grad.item() == 5

    graph.backward()

    opt.zero_grad()

    a.backward(Tensor(-2.0))

    opt.step()

    assert a.item() == 0.5
