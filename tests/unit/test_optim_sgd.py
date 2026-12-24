from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("lr", [True, "0.1", None, np.array([1.0])])
def test_bad_type(lr: Any) -> None:
    with pytest.raises(TypeError):
        optim.SGD([nn.Parameter(1.0)], lr)


@pytest.mark.parametrize("lr", [-1.0, np.nan, np.inf, -np.inf])
def test_bad_value(lr: float) -> None:
    with pytest.raises(ValueError):
        optim.SGD([nn.Parameter(1.0)], lr)


def test_lifecycle() -> None:
    p = nn.Parameter(3.0)

    opt = optim.SGD([p], lr=0.125)

    opt.step()

    loss = p * p

    loss.backward()
    loss.backward()

    opt.step()

    assert opt.params[0] is p
    assert p.item() == 1.5
    assert p.grad is not None and p.grad.item() == 12

    with pytest.raises(RuntimeError, match="changed after forward"):
        loss.backward()

    opt.step()

    assert p.item() == 0

    opt.zero_grad()

    assert p.grad is None


def test_zero_lr() -> None:
    p = nn.Parameter(2.0)

    loss = p * p

    loss.backward()

    optim.SGD([p], lr=0).step()

    loss.backward()

    assert p.item() == 2
    assert p.grad is not None and p.grad.item() == 8


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_selection(dtype: Any) -> None:
    p = nn.Parameter([[1.0, 2.0]], dtype=dtype)

    frozen = nn.Parameter(3.0, requires_grad=False)
    unused = nn.Parameter(4.0)

    (p * Tensor([[2.0, 0.0]], dtype=dtype)).sum().backward()

    optim.SGD([p, frozen, unused], lr=0.5).step()

    np.testing.assert_array_equal(
        p.numpy(),
        np.array([[0, 2]], dtype=dtype),
        strict=True,
    )

    assert frozen.item() == 3
    assert unused.item() == 4


@pytest.mark.parametrize(
    "value,scale",
    [
        (1.0, np.nan),
        (np.inf, 1.0),
        (60000.0, -60000.0),
    ],
)
def test_failure_preserves_all(value: float, scale: float) -> None:
    first = nn.Parameter(2.0)
    last = nn.Parameter(value, dtype=np.float16)

    loss = first * first

    loss.backward()

    last.backward(Tensor(scale, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        optim.SGD([first, last], lr=1.0).step()

    assert first.item() == 2
    assert last.item() == value

    loss.backward()

    assert first.grad is not None and first.grad.item() == 8


def test_half_intermediate() -> None:
    p = nn.Parameter(60000.0, dtype=np.float16)

    p.backward(Tensor(60000.0, dtype=np.float16))

    optim.SGD([p], lr=2.0).step()

    assert p.item() == -60000


def test_scalar_convergence() -> None:
    p = nn.Parameter(0.0)

    opt = optim.SGD([p], lr=0.1)

    for _ in range(100):
        opt.zero_grad()

        ((p - 5) ** 2).backward(retain_graph=False)

        opt.step()

    assert p.item() == pytest.approx(5.0, abs=1e-8)
