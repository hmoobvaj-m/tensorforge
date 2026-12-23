from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_extreme_logits(dtype: Any) -> None:
    x = Tensor(
        [1000, 0, -1000],
        dtype=dtype,
        requires_grad=True,
    )

    with np.errstate(all="raise"):
        p = x.softmax()
        lp = x.log_softmax()

        lp.backward(Tensor([0, 0, 1], dtype=dtype))

    assert x.grad is not None

    np.testing.assert_array_equal(
        p.numpy(),
        np.array([1, 0, 0], dtype=dtype),
        strict=True,
    )

    np.testing.assert_array_equal(
        lp.numpy(),
        np.array([0, -1000, -2000], dtype=dtype),
        strict=True,
    )

    np.testing.assert_array_equal(
        x.grad.numpy(),
        np.array([-1, 0, 1], dtype=dtype),
        strict=True,
    )


@pytest.mark.parametrize(
    "layer",
    [nn.Softmax(1), nn.LogSoftmax(-3)],
)
def test_channels(layer: nn.Module) -> None:
    rng = np.random.default_rng(733)

    x = Tensor(
        rng.normal(size=(2, 4, 3, 5)),
        requires_grad=True,
    )

    y = layer(x)

    p = np.exp(y.numpy()) if isinstance(layer, nn.LogSoftmax) else y.numpy()

    np.testing.assert_allclose(
        p.sum(axis=1),
        1.0,
    )

    y.backward(Tensor(rng.normal(size=x.shape)))

    assert x.grad is not None

    np.testing.assert_allclose(
        x.grad.numpy().sum(axis=1),
        0,
        atol=1e-12,
    )

    assert not layer.state_dict()

    with tf.no_grad():
        shifted = layer.eval()(x + Tensor(rng.normal(size=(2, 1, 3, 5))))

        assert not shifted.requires_grad

        np.testing.assert_allclose(
            shifted.numpy(),
            y.numpy(),
            atol=1e-12,
        )


@pytest.mark.parametrize("cls", [nn.Softmax, nn.LogSoftmax])
def test_invalid(cls: Any) -> None:
    for axis in (True, np.bool_(False), 1.5, None, (0, 1)):
        with pytest.raises(TypeError):
            cls(axis)

    for axis in (-3, 2):
        with pytest.raises(IndexError):
            cls(axis)(Tensor([[1.0]]))

    with pytest.raises(TypeError):
        cls()(Tensor([1, 2]))

    with pytest.raises(TypeError):
        cls()([1.0])


def test_half_precision_reductions() -> None:
    x = Tensor(
        np.zeros(65536, dtype=np.float16),
        requires_grad=True,
    )

    y = x.log_softmax()

    y.backward(Tensor(np.ones(x.shape, dtype=np.float16)))

    assert x.grad is not None

    np.testing.assert_allclose(
        y.numpy(),
        -np.log(65536),
        atol=0.005,
    )

    np.testing.assert_array_equal(
        x.grad.numpy(),
        0,
    )
