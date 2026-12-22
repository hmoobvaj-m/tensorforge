from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import DTypeLike
from tensorforge import Tensor


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize(
    ("shape", "transform"),
    [
        ((2, 3), lambda x: x.reshape(3, 2)),
        ((2, 3), lambda x: x.reshape(-1, 1)),
        ((), lambda x: x.reshape(1)),
        ((1,), lambda x: x.reshape()),
        ((0, 3), lambda x: x.reshape(3, 0)),
        ((2, 3, 4), lambda x: x.flatten()),
        ((), lambda x: x.flatten()),
        ((0, 3), lambda x: x.flatten()),
        ((1, 2, 1), lambda x: x.squeeze()),
        ((1, 2, 1), lambda x: x.squeeze(-1)),
        ((1, 2, 1), lambda x: x.squeeze((0, 2))),
        ((2, 3), lambda x: x.squeeze()),
        ((1, 1), lambda x: x.squeeze()),
        ((2, 3), lambda x: x.unsqueeze(0)),
        ((2, 3), lambda x: x.unsqueeze(-1)),
        ((), lambda x: x.unsqueeze(0)),
        ((0, 2), lambda x: x.unsqueeze(1)),
    ],
)
def test_shape_pullback(
    shape: tuple[int, ...], transform: Callable[[Tensor], Tensor], dtype: DTypeLike
) -> None:
    data = np.arange(np.prod(shape, dtype=int), dtype=dtype).reshape(shape)
    x = Tensor(data, requires_grad=True)
    y = transform(x)
    assert y.requires_grad and not y.is_leaf
    y.backward(Tensor(data.reshape(y.shape) + np.ones(y.shape, dtype=dtype)))
    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), data + np.ones_like(data), strict=True)
    assert y.grad is None


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 2, 2), (0, 3, 2)])
@pytest.mark.parametrize("axes", [(2, 0, 1), (-1, 0, 1), (1, 2, 0)])
def test_permuted_gradient(shape: tuple[int, ...], axes: tuple[int, ...]) -> None:
    x = Tensor(np.zeros(shape), requires_grad=True)
    y = x.transpose(*axes)
    seed = np.arange(y.size, dtype=np.float64).reshape(y.shape)
    y.backward(Tensor(seed))
    assert x.grad is not None
    actual = x.grad.numpy()
    assert actual.shape == shape
    for position in np.ndindex(shape):
        assert actual[position] == seed[tuple(position[axis] for axis in axes)]


def test_shared_transformation_accumulates() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x.T
    out = y + 2 * y
    seed = Tensor([[1.0, 2.0], [3.0, 4.0]])
    for count in (1, 2):
        out.backward(seed)
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), 3 * count * seed.numpy().T)


def test_scalar_transpose() -> None:
    x = Tensor(3.0, requires_grad=True)
    x.transpose().backward()
    assert x.grad is not None
    assert x.grad.shape == ()
    assert x.grad.item() == 1.0
