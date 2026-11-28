import operator
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import DTypeLike
from tensorforge import Tensor


def grad(tensor: Tensor) -> Tensor:
    result = tensor.grad
    assert result is not None
    return result


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_leaf_backward(dtype: DTypeLike) -> None:
    x = Tensor(3.0, dtype=dtype, requires_grad=True)

    assert x.is_leaf and x.requires_grad and x.grad is None

    x.backward()

    assert grad(x).item() == 1
    assert grad(x).dtype == x.dtype
    assert not grad(x).requires_grad


@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.uint64])
def test_nonfloating_tracking(dtype: DTypeLike) -> None:
    with pytest.raises(TypeError, match="floating-point"):
        Tensor(1, dtype=dtype, requires_grad=True)


@pytest.mark.parametrize("factory", [Tensor])
def test_invalid_tracking_flag(factory: Callable[..., Tensor]) -> None:
    with pytest.raises(TypeError, match="must be a bool"):
        factory(1.0, requires_grad=1)


def test_shared_graph_and_repeated_backward() -> None:
    x = Tensor(3.0, requires_grad=True)
    w = Tensor(2.0, requires_grad=True)

    z = x * w
    assert isinstance(z, Tensor)

    square = z * z
    assert isinstance(square, Tensor)

    loss = square + z
    assert isinstance(loss, Tensor)

    assert loss.requires_grad and not loss.is_leaf
    assert loss.item() == 42

    loss.backward()

    assert grad(x).item() == 26
    assert grad(w).item() == 39
    assert z.grad is None and loss.grad is None

    loss.backward()

    assert grad(x).item() == 52
    assert grad(w).item() == 78

    x.zero_grad()
    assert x.grad is None

    loss.backward()

    assert grad(x).item() == 26
    assert grad(w).item() == 117


@pytest.mark.parametrize("op", [operator.add, operator.mul])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("constant", [2, 2.0, np.float32(2), Tensor(2.0)])
def test_constant_operands(op: Callable[..., object], reverse: bool, constant: object) -> None:
    x = Tensor(3.0, requires_grad=True)
    y = op(constant, x) if reverse else op(x, constant)

    assert isinstance(y, Tensor)

    y.backward()

    assert grad(x).item() == (1 if op is operator.add else 2)

    if isinstance(constant, Tensor):
        assert constant.grad is None


def test_broadcast_add() -> None:
    x = Tensor([[1.0], [2.0]], requires_grad=True)
    b = Tensor([3.0, 4.0, 5.0], requires_grad=True)
    y = x + b

    assert isinstance(y, Tensor)

    y.backward(Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    np.testing.assert_array_equal(grad(x).numpy(), [[6], [15]])
    np.testing.assert_array_equal(grad(b).numpy(), [5, 7, 9])


def test_broadcast_multiply_scalar() -> None:
    x = Tensor(2.0, requires_grad=True)
    w = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x * w

    assert isinstance(y, Tensor)

    y.backward(Tensor([[1.0, 2.0], [3.0, 4.0]]))

    assert grad(x).item() == 30
    np.testing.assert_array_equal(grad(w).numpy(), [[2, 4], [6, 8]])


def test_empty_broadcast() -> None:
    x = Tensor(np.empty((0, 3)), requires_grad=True)
    b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x + b

    assert isinstance(y, Tensor)

    y.backward(Tensor(np.empty((0, 3))))

    assert grad(x).shape == (0, 3)
    np.testing.assert_array_equal(grad(b).numpy(), [0, 0, 0])


def test_mixed_dtype_gradient() -> None:
    x = Tensor([2.0], dtype=np.float32, requires_grad=True)
    w = Tensor([3.0], dtype=np.float64, requires_grad=True)
    y = x * w

    assert isinstance(y, Tensor)

    y.backward(Tensor([1.0], dtype=np.float64))

    assert grad(x).dtype == x.dtype and grad(w).dtype == w.dtype
    assert grad(x).item() == 3 and grad(w).item() == 2


def test_detach_and_gradient_ownership() -> None:
    x = Tensor([2.0], requires_grad=True)
    y = x * x

    assert isinstance(y, Tensor)

    detached = y.detach()

    assert detached.is_leaf and not detached.requires_grad
    assert not np.shares_memory(detached._data, y._data)

    y.backward(Tensor([1.0]))

    exported = grad(x)
    internal = x._grad

    assert internal is not None
    assert not np.shares_memory(exported._data, internal)

    exported._data[0] = 99

    assert grad(x).item() == 4
    assert x.item() == 2


def test_untracked_backward() -> None:
    with pytest.raises(RuntimeError):
        Tensor(2.0).backward()


def test_invalid_seeds() -> None:
    x = Tensor([2.0], requires_grad=True)

    with pytest.raises(ValueError, match="explicit gradient"):
        x.backward()

    with pytest.raises(ValueError, match="shape"):
        x.backward(Tensor(1.0))

    with pytest.raises(TypeError, match="dtype"):
        x.backward(Tensor([1]))

    with pytest.raises(ValueError, match="Higher-order"):
        x.backward(Tensor([1.0], requires_grad=True))

    assert x.grad is None


@pytest.mark.parametrize("op", [Tensor.backward])
def test_invalid_seed_type(op: Callable[..., None]) -> None:
    with pytest.raises(TypeError, match="must be a Tensor"):
        op(Tensor(2.0, requires_grad=True), 1.0)


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: x - 1,
        lambda x: 1 - x,
        lambda x: x / 2,
        lambda x: 2 / x,
        lambda x: x**2,
        lambda x: 2**x,
        lambda x: -x,
        lambda x: x.reshape(-1),
        lambda x: x.transpose(),
        lambda x: x.T,
        lambda x: x.flatten(),
        lambda x: x.squeeze(),
        lambda x: x.unsqueeze(0),
        lambda x: x.sum(),
        lambda x: x.mean(),
        lambda x: x.max(),
        lambda x: x.min(),
        lambda x: x.matmul(Tensor([1.0])),
        lambda x: Tensor([1.0]) @ x,
        lambda x: Tensor([1.0]) - x,
    ],
)
def test_unsupported_tracked_operations(operation: Callable[[Tensor], object]) -> None:
    with pytest.raises(NotImplementedError):
        operation(Tensor([2.0], requires_grad=True))


def test_deep_graph() -> None:
    x = Tensor(1.0, requires_grad=True)
    result = x

    for _ in range(1500):
        next_result = result + 1
        assert isinstance(next_result, Tensor)
        result = next_result

    result.backward()

    assert grad(x).item() == 1


def test_failed_backward_does_not_commit_gradients() -> None:
    x = Tensor(0.0, dtype=np.float32, requires_grad=True)
    y = Tensor(0.0, dtype=np.float32, requires_grad=True)

    product = x * 2
    assert isinstance(product, Tensor)

    result = product + y
    assert isinstance(result, Tensor)

    y.backward()

    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        result.backward(Tensor(np.finfo(np.float32).max, dtype=np.float32))

    assert x.grad is None
    assert grad(y).item() == 1


def test_finite_difference() -> None:
    def evaluate(value: float) -> float:
        return (value * 2 + value) ** 2

    x = Tensor(3.0, dtype=np.float64, requires_grad=True)

    product = x * 2
    assert isinstance(product, Tensor)

    z = product + x
    assert isinstance(z, Tensor)

    loss = z * z
    assert isinstance(loss, Tensor)

    loss.backward()

    h = 1e-5
    expected = (evaluate(3 + h) - evaluate(3 - h)) / (2 * h)

    assert grad(x).item() == pytest.approx(expected, rel=1e-8)
