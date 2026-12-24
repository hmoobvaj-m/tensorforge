from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize("bad", [0, 1, None, "false", np.bool_(True)])
def test_flag_type(bad: Any) -> None:
    with pytest.raises(TypeError, match="nesterov"):
        optim.SGD(
            [nn.Parameter(1.0)],
            0.1,
            momentum=0.5,
            nesterov=bad,
        )


def test_requires_momentum() -> None:
    p = nn.Parameter(1.0)

    assert optim.SGD([p], 0.1).nesterov is False

    with pytest.raises(ValueError, match="positive momentum"):
        optim.SGD([p], 0.1, nesterov=True)


def test_direction_and_history() -> None:
    p = nn.Parameter(10.0)

    opt = optim.SGD(
        [p],
        0.25,
        momentum=0.5,
        nesterov=True,
    )

    assert opt.nesterov is True

    cases = [
        (4.0, 8.5),
        (None, 8.5),
        (0.0, 8.25),
        (-2.0, 8.875),
    ]

    for gradient, expected in cases:
        opt.zero_grad()

        if gradient is not None:
            p.backward(Tensor(gradient))

        opt.step()

        assert p.item() == expected

        if gradient is not None:
            assert p.grad is not None
            assert p.grad.item() == gradient


def test_failed_correction_preserves_history() -> None:
    a = nn.Parameter(10.0)
    b = nn.Parameter(0.0, dtype=np.float16)

    opt = optim.SGD(
        [a, b],
        2.0,
        momentum=0.5,
        nesterov=True,
    )

    a.backward(Tensor(2.0))

    opt.step()
    opt.zero_grad()

    graph = a * a

    a.backward(Tensor(5.0))
    b.backward(Tensor(24000.0, dtype=np.float16))

    with pytest.raises(FloatingPointError):
        opt.step()

    assert a.item() == 4
    assert b.item() == 0

    graph.backward()

    opt.zero_grad()

    a.backward(Tensor(0.0))
    b.backward(Tensor(0.0, dtype=np.float16))

    opt.step()

    assert a.item() == 3
    assert b.item() == 0
