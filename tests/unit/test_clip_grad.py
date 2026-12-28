from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim
from tensorforge.nn.utils import clip_grad_norm_, clip_grad_value_


def test_global() -> None:
    a = nn.Parameter(1.0)
    b = nn.Parameter(2.0)

    loss = 3 * a + 4 * b

    loss.backward()
    loss.backward()

    frozen = nn.Parameter(
        1.0,
        requires_grad=False,
    )

    unused = nn.Parameter(2.0)

    assert (
        clip_grad_norm_(
            iter([a, frozen, b, a, unused]),
            2,
        )
        == 10
    )

    assert unused.grad is None
    assert frozen.grad is None

    assert a.grad is not None
    assert b.grad is not None

    assert a.grad.item() == pytest.approx(12 / 10.000001)
    assert b.grad.item() == pytest.approx(16 / 10.000001)

    assert a.item() == 1
    assert b.item() == 2

    loss.backward()

    assert a.grad.item() == pytest.approx(3 + 12 / 10.000001)


def test_empty() -> None:
    assert clip_grad_norm_([], 2) == 0

    clip_grad_value_([], 1)

    for data in (np.empty(0), np.zeros(2)):
        p = nn.Parameter(data)

        p.backward(Tensor(data))

        assert clip_grad_norm_(p, 0) == 0


@pytest.mark.parametrize(
    "bad,error",
    [
        (True, TypeError),
        ("1", TypeError),
        (-1, ValueError),
        (10**400, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
    ],
)
def test_limits(bad: Any, error: type[Exception]) -> None:
    for fn in (clip_grad_norm_, clip_grad_value_):
        with pytest.raises(error):
            fn([], bad)


@pytest.mark.parametrize(
    "fn",
    [clip_grad_norm_, clip_grad_value_],
)
def test_failure(fn: Any) -> None:
    p = nn.Parameter(1.0)
    q = nn.Parameter(2.0)

    p.backward(Tensor(10.0))
    q.backward(Tensor(np.nan))

    with pytest.raises(FloatingPointError):
        fn([p, q], 1)

    with pytest.raises(TypeError):
        fn([p, Tensor(1.0)], 1)

    assert p.grad is not None
    assert p.grad.item() == 10


def test_extreme() -> None:
    p = nn.Parameter([1.0, 2.0])

    p.backward(Tensor([3e200, -4e200]))

    with np.errstate(all="raise"):
        assert clip_grad_norm_(p, 1e-150) == pytest.approx(5e200)

    assert p.grad is not None

    np.testing.assert_allclose(
        p.grad.numpy(),
        [6e-151, -8e-151],
        rtol=1e-12,
        atol=0,
    )

    q = nn.Parameter([1.0, 1.0])

    q.backward(Tensor([1.5e308, 1.5e308]))

    with pytest.raises(FloatingPointError):
        clip_grad_norm_(q, 1)


def test_step() -> None:
    p = nn.Parameter(3.0)

    opt = optim.SGD(
        [p],
        lr=0.5,
        momentum=0.9,
    )

    p.backward(Tensor(8.0))

    assert clip_grad_norm_(p, 10) == 8

    clip_grad_value_(p, 2)

    assert opt.state_dict()["slots"] == [None]

    opt.step()

    assert p.item() == 2

    assert clip_grad_norm_(p, 0) == 2

    assert p.grad is not None
    assert p.grad.item() == 0

    assert opt.state_dict()["slots"][0].item() == 2
