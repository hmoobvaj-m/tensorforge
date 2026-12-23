from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize(
    "layer,low,mid,deriv",
    [
        (nn.Sigmoid(), 0, 0.5, 0.25),
        (nn.Tanh(), -1, 0.0, 1.0),
    ],
)
def test_limits(
    dtype: Any,
    layer: nn.Module,
    low: int,
    mid: float,
    deriv: float,
) -> None:
    x = Tensor(
        [-np.inf, -1000, 0, 1000, np.inf],
        dtype=dtype,
        requires_grad=True,
    )

    with np.errstate(all="raise"):
        y = layer(x)
        y.sum().backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        y.numpy(),
        np.array([low, low, mid, 1, 1], dtype=dtype),
        strict=True,
    )

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.array([0, 0, deriv, 0, 0], dtype=dtype),
        strict=True,
    )

    assert not layer.state_dict()

    with tf.no_grad():
        out = layer.eval()(x)

        assert not out.requires_grad

        np.testing.assert_array_equal(
            out.numpy(),
            y.numpy(),
        )


@pytest.mark.parametrize("layer", [nn.Sigmoid(), nn.Tanh()])
def test_invalid_input(layer: nn.Module) -> None:
    with pytest.raises(TypeError):
        layer(1.0)

    with pytest.raises(TypeError):
        layer(Tensor([1, 2]))


def test_sigmoid_negative_tail() -> None:
    x = Tensor(
        -90.0,
        dtype=np.float32,
        requires_grad=True,
    )

    with np.errstate(over="raise"):
        y = x.sigmoid()
        y.backward()

    assert x.grad is not None
    assert 0 < y.item() < 1e-38
    assert x.grad.item() == y.item()


def test_shared_input() -> None:
    x = Tensor(0.0, requires_grad=True)

    y = x.sigmoid() + x.tanh()

    y.backward()
    y.backward()

    assert x.grad is not None
    assert x.grad.item() == 2.5
