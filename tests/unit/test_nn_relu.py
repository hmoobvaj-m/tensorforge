from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("slope", [None, 0.0, 0.25, -0.5])
def test_forward_backward(dtype: Any, slope: float | None) -> None:
    layer = nn.ReLU() if slope is None else nn.LeakyReLU(slope)
    a = 0.0 if slope is None else slope

    x = Tensor([-2, 0, 3], dtype=dtype, requires_grad=True)
    y = layer(x)

    np.testing.assert_array_equal(
        y.numpy(),
        np.array([-2 * a, 0, 3], dtype=dtype),
        strict=True,
    )

    y.backward(Tensor([4, -2, 5], dtype=dtype))

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.array([4 * a, -2 * a, 5], dtype=dtype),
        strict=True,
    )

    assert not layer.state_dict()
    assert list(layer.parameters()) == []

    with tf.no_grad():
        out = layer.eval()(x)
        assert not out.requires_grad
        np.testing.assert_array_equal(out.numpy(), y.numpy())


def test_shared_input() -> None:
    x = Tensor(-2.0, requires_grad=True)

    y = x.relu() + x.leaky_relu() + x
    y.backward()

    assert x.grad is not None
    assert x.grad.item() == pytest.approx(1.01)
    assert x.item() == -2


def test_chain_and_version() -> None:
    layer = nn.Linear(2, 2, bias=False, dtype=np.float64)

    layer.load_state_dict({"weight": Tensor([[1.0, -1.0], [1.0, 1.0]])})

    x = Tensor([1.0, 2.0], requires_grad=True)

    y = nn.ReLU()(layer(x))
    y.sum().backward()

    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), [1, 1])

    assert layer.weight.grad is not None

    np.testing.assert_array_equal(
        layer.weight.grad.numpy(),
        [[0, 0], [1, 2]],
    )

    stale = layer.weight.relu().sum()

    layer.reset_parameters()

    with pytest.raises(RuntimeError, match="Recompute"):
        stale.backward()


@pytest.mark.parametrize("bad", [True, "x", None, np.inf, np.nan])
def test_bad_slope(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        nn.LeakyReLU(bad)

    with pytest.raises((TypeError, ValueError)):
        Tensor(1.0).leaky_relu(bad)


@pytest.mark.parametrize("layer", [nn.ReLU(), nn.LeakyReLU()])
def test_bad_input(layer: nn.Module) -> None:
    with pytest.raises(TypeError):
        layer(1.0)

    with pytest.raises(TypeError):
        layer(Tensor([1, 2]))
