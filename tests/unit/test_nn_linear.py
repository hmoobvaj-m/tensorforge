from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn
from tensorforge.nn.functional import linear


@pytest.mark.parametrize(
    "shape",
    [
        (3,),
        (4, 3),
        (2, 4, 3),
        (0, 3),
        (2, 0, 3),
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_analytical(
    shape: tuple[int, ...],
    bias: bool,
) -> None:
    rng = np.random.default_rng(72)

    layer = nn.Linear(
        3,
        2,
        bias,
        dtype=np.float64,
        generator=rng,
    )

    data = rng.normal(size=shape)

    x = Tensor(data, requires_grad=True)

    y = layer(x)

    assert y.shape == (*shape[:-1], 2)

    w = layer.weight.numpy()

    expected = data @ w.T

    if layer.bias is not None:
        expected += layer.bias.numpy()

    np.testing.assert_allclose(
        y.numpy(),
        expected,
    )

    seed = rng.normal(size=y.shape)

    y.backward(Tensor(seed))

    assert x.grad is not None
    assert layer.weight.grad is not None

    np.testing.assert_allclose(
        x.grad.numpy(),
        seed @ w,
    )

    g = seed.reshape(-1, 2)

    np.testing.assert_allclose(
        layer.weight.grad.numpy(),
        g.T @ data.reshape(-1, 3),
        atol=1e-12,
    )

    if layer.bias is not None:
        assert layer.bias.grad is not None

        np.testing.assert_allclose(
            layer.bias.grad.numpy(),
            g.sum(axis=0),
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64],
)
def test_reset(dtype: Any) -> None:
    layer = nn.Linear(
        4,
        3,
        dtype=dtype,
        generator=np.random.default_rng(1),
    )

    w, b = layer.weight, layer.bias

    assert b is not None

    assert (layer.in_features, layer.out_features) == (4, 3)

    assert w.dtype == b.dtype == dtype

    rng = np.random.default_rng(1)

    np.testing.assert_array_equal(
        w.numpy(),
        rng.uniform(-0.5, 0.5, (3, 4)).astype(dtype),
    )

    np.testing.assert_array_equal(
        b.numpy(),
        rng.uniform(-0.5, 0.5, 3).astype(dtype),
    )

    loss = layer(Tensor(np.ones(4, dtype=dtype))).sum()

    loss.backward()

    layer.reset_parameters(generator=np.random.default_rng(2))

    assert layer.weight is w and layer.bias is b

    assert w.grad is None and b.grad is None

    with pytest.raises(RuntimeError, match="Recompute"):
        loss.backward()


@pytest.mark.parametrize("bias", [True, False])
def test_checkpoint(tmp_path: Path, bias: bool) -> None:
    layer = nn.Linear(3, 2, bias=bias)

    assert layer.weight.dtype == np.float32

    assert list(layer.state_dict()) == (["weight", "bias"] if bias else ["weight"])

    x = Tensor(
        [1, 2, 3],
        dtype=np.float32,
    )

    p = tmp_path / "linear.safetensors"

    tf.save(layer.state_dict(), p)

    other = nn.Linear(3, 2, bias=bias)

    other.load_state_dict(tf.load(p))

    with tf.no_grad():
        y = other.eval()(x)

        assert not y.requires_grad

        np.testing.assert_array_equal(
            y.numpy(),
            layer(x).numpy(),
        )


@pytest.mark.parametrize(
    "args",
    [
        (True, 2),
        (3, 2.5),
        (2, 3, 1),
    ],
)
def test_invalid_types(args: Any) -> None:
    with pytest.raises(TypeError):
        nn.Linear(*args)


@pytest.mark.parametrize(
    "args",
    [(0, 2), (2, -1)],
)
def test_invalid_dimensions(args: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        nn.Linear(*args)


def test_validation() -> None:
    with pytest.raises(TypeError):
        nn.Linear(2, 3, dtype=np.int64)

    x = Tensor([1.0, 2.0])

    w = Tensor([[1.0, 2.0]])

    bad: Any = 1

    for args in [
        (bad, w),
        (x, bad),
        (x, w, bad),
        (x, w, Tensor([1])),
        (Tensor([1, 2]), w),
    ]:
        with pytest.raises(TypeError):
            linear(*args)

    for args in [
        (x, x),
        (x, Tensor(np.empty((0, 2)))),
        (Tensor(1.0), w),
        (Tensor([1.0]), w),
        (x, w, Tensor([[1.0]])),
    ]:
        with pytest.raises(ValueError):
            linear(*args)
