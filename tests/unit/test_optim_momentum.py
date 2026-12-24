from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("bad", [True, None, "0.9", np.array([0.9])])
def test_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        optim.SGD([nn.Parameter(1.0)], 0.1, momentum=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.1, np.nan, np.inf, -np.inf])
def test_range(bad: float) -> None:
    with pytest.raises(ValueError):
        optim.SGD([nn.Parameter(1.0)], 0.1, momentum=bad)


def test_history_and_missing_gradients() -> None:
    a = nn.Parameter(10.0)
    b = nn.Parameter(10.0)

    opt = optim.SGD([a, b], 0.25, momentum=0.5)

    assert opt.momentum == 0.5

    a.backward(Tensor(4.0))

    opt.step()

    assert a.item() == 9
    assert b.item() == 10

    assert a.grad is not None and a.grad.item() == 4

    opt.zero_grad()

    b.backward(Tensor(-8.0))

    opt.step()

    assert a.item() == 9
    assert b.item() == 12

    opt.zero_grad()

    a.backward(Tensor(0.0))
    b.backward(Tensor(0.0))

    opt.step()

    assert a.item() == 8.5
    assert b.item() == 13


def test_rollback() -> None:
    a = nn.Parameter(10.0)
    b = nn.Parameter(0.0, dtype=np.float16)

    opt = optim.SGD([a, b], 2.0, momentum=0.5)

    a.backward(Tensor(2.0))

    opt.step()
    opt.zero_grad()

    graph = a * a

    a.backward(Tensor(5.0))
    b.backward(Tensor(60000.0, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        opt.step()

    assert a.item() == 6
    assert b.item() == 0

    assert a.grad is not None and a.grad.item() == 5

    graph.backward()

    opt.zero_grad()

    a.backward(Tensor(0.0))
    b.backward(Tensor(0.0, dtype=np.float16))

    opt.step()

    assert a.item() == 4
    assert b.item() == 0


def test_disabled_and_zero_rate() -> None:
    a = nn.Parameter(4.0)
    b = nn.Parameter(4.0)

    plain = optim.SGD([a], 0.125)

    disabled = optim.SGD([b], 0.125, momentum=0.0)

    for _ in range(5):
        (a * a + b * b).backward()

        plain.step()
        disabled.step()

        assert a.item() == b.item()

        plain.zero_grad()
        disabled.zero_grad()

    frozen = optim.SGD([a], 0.0, momentum=0.9)

    graph = a * a

    graph.backward()

    frozen.step()

    graph.backward()

    assert a.item() == b.item()


def test_half_buffer_can_exceed_half_range() -> None:
    p = nn.Parameter(0.0, dtype=np.float16)

    opt = optim.SGD([p], 0.25, momentum=0.5)

    for _ in range(2):
        opt.zero_grad()

        p.backward(Tensor(60000.0, dtype=np.float16))

        opt.step()

    assert p.item() == float(np.float16(-37500.0))
