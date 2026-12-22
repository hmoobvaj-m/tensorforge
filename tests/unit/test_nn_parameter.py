import numpy as np
import pytest
import tensorforge as tf
from tensorforge.nn import Parameter


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (0, 2)])
def test_parameter_storage(
    dtype: type[np.floating],
    shape: tuple[int, ...],
) -> None:
    data = np.ones(shape, dtype=dtype)

    p = tf.nn.Parameter(data)

    data.fill(0)

    assert isinstance(p, tf.Tensor)
    assert p.is_leaf
    assert p.requires_grad
    assert p.grad is None

    np.testing.assert_array_equal(
        p.numpy(),
        np.ones(shape, dtype=dtype),
        strict=True,
    )


@pytest.mark.parametrize("tracked", [True, False])
@pytest.mark.parametrize("value", [1, True])
def test_nonfloating_parameter(value: int, tracked: bool) -> None:
    with pytest.raises(TypeError, match="floating-point"):
        Parameter(value, requires_grad=tracked)


def test_explicit_dtype() -> None:
    p = Parameter([1, 2], dtype=np.float32)

    assert p.dtype == np.dtype(np.float32)


def test_from_intermediate() -> None:
    x = tf.Tensor(3.0, requires_grad=True)
    y = x * 2

    p = Parameter(y)

    assert p.is_leaf
    assert p.item() == 6

    p.backward()

    assert x.grad is None

    y.backward()

    assert x.grad is not None and x.grad.item() == 2


def test_copy_does_not_inherit_grad() -> None:
    p = Parameter(2.0)

    p.backward()

    q = Parameter(p)

    assert q is not p
    assert q.grad is None
    assert p.grad is not None and p.grad.item() == 1


def test_frozen_weight() -> None:
    w = Parameter([[3.0]], requires_grad=False)
    x = tf.Tensor([[2.0]], requires_grad=True)

    (x @ w).sum().backward()

    assert isinstance(w, Parameter)
    assert w.is_leaf
    assert w.grad is None

    assert x.grad is not None and x.grad.item() == 3


def test_parameter_operations() -> None:
    p = Parameter([[2.0]])

    for result in (
        p + p,
        -p,
        p.T,
        p.flatten(),
        p @ p,
        p.sum(),
        p.detach(),
    ):
        assert type(result) is tf.Tensor


def test_inference_and_accumulation() -> None:
    with tf.no_grad():
        p = Parameter(3.0)

        assert p.requires_grad
        assert not (p * p).requires_grad

    loss = p * p + p

    loss.backward()
    loss.backward(retain_graph=False)

    assert p.grad is not None and p.grad.item() == 14
    assert type(p.grad) is tf.Tensor

    p.zero_grad()

    assert p.grad is None
