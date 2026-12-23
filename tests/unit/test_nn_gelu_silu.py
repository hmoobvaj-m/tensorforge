from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "layer",
    [
        nn.GELU(),
        nn.GELU("tanh"),
        nn.SiLU(),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_limits(layer: nn.Module, dtype: Any) -> None:
    x = Tensor(
        [-1000, 0, 1000],
        dtype=dtype,
        requires_grad=True,
    )

    with np.errstate(over="raise", invalid="raise"):
        y = layer(x)
        y.sum().backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        y.numpy(),
        np.array([0, 0, 1000], dtype=dtype),
        strict=True,
    )

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.array([0, 0.5, 1], dtype=dtype),
        strict=True,
    )

    assert not layer.state_dict()

    with tf.no_grad():
        assert not layer.eval()(x).requires_grad


@pytest.mark.parametrize("layer", [nn.GELU(), nn.SiLU()])
def test_invalid(layer: nn.Module) -> None:
    with pytest.raises(TypeError):
        layer(1.0)

    with pytest.raises(TypeError):
        layer(Tensor(1))


@pytest.mark.parametrize(
    "mode,error",
    [
        (None, TypeError),
        ("fast", ValueError),
    ],
)
def test_mode(mode: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        nn.GELU(mode)

    with pytest.raises(error):
        Tensor(1.0).gelu(mode)


def test_negative_tail() -> None:
    assert Tensor(-10.0).gelu().item() == pytest.approx(
        -7.61985302416e-23,
        rel=1e-10,
        abs=0,
    )


def test_shared_input() -> None:
    x = Tensor(0.0, requires_grad=True)

    y = x.gelu() + x.silu()

    y.backward()
    y.backward()

    assert x.grad is not None
    assert x.grad.item() == 2.0
