import operator
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import DTypeLike
from tensorforge import Tensor
from tensorforge._grad_rules import binary_pullback


def grad(tensor: Tensor) -> Tensor:
    result = tensor.grad
    assert result is not None
    return result


@pytest.mark.parametrize(
    ("op", "direct", "reflected"),
    [
        (operator.sub, 1.0, -1.0),
        (operator.truediv, 0.5, -2 / 9),
        (operator.pow, 6.0, 8 * np.log(2)),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("constant", [2, 2.0, np.float32(2), Tensor(2.0)])
def test_constant_gradients(
    op: Callable[..., object], direct: float, reflected: float, reverse: bool, constant: object
) -> None:
    x = Tensor(3.0, requires_grad=True)
    y = op(constant, x) if reverse else op(x, constant)

    assert isinstance(y, Tensor)
    y.backward()

    assert grad(x).item() == pytest.approx(reflected if reverse else direct)

    if isinstance(constant, Tensor):
        assert constant.grad is None


@pytest.mark.parametrize("op", [operator.sub, operator.truediv, operator.pow])
def test_finite_difference(op: Callable[..., object]) -> None:
    a, b = 2.3, 1.7
    x, w = Tensor(a, requires_grad=True), Tensor(b, requires_grad=True)
    result = op(x, w)

    assert isinstance(result, Tensor)
    result.backward()

    def evaluate(left: float, right: float) -> float:
        value = op(left, right)
        assert isinstance(value, float)
        return value

    h = 1e-5
    expected_x = (evaluate(a + h, b) - evaluate(a - h, b)) / (2 * h)
    expected_w = (evaluate(a, b + h) - evaluate(a, b - h)) / (2 * h)

    assert grad(x).item() == pytest.approx(expected_x, rel=1e-8)
    assert grad(w).item() == pytest.approx(expected_w, rel=1e-8)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_negation(dtype: DTypeLike) -> None:
    x = Tensor([1, -2, 3], dtype=dtype, requires_grad=True)
    y = -x

    assert y.requires_grad and not y.is_leaf

    y.backward(Tensor([2, -3, 4], dtype=dtype))

    np.testing.assert_array_equal(y.numpy(), [-1, 2, -3])
    np.testing.assert_array_equal(grad(x).numpy(), [-2, 3, -4])
    assert grad(x).dtype == x.dtype


@pytest.mark.parametrize(
    ("base", "exponent", "expected"),
    [
        (0.0, 0, 0.0),
        (-2.0, 3, 12.0),
        (-2.0, 2, -4.0),
        (4.0, 0.5, 0.25),
        (0.0, 1, 1.0),
        (0.0, 2, 0.0),
    ],
)
def test_power_base_derivative(base: float, exponent: float, expected: float) -> None:
    x = Tensor(base, requires_grad=True)

    with np.errstate(all="raise"):
        y = x**exponent
        assert isinstance(y, Tensor)
        y.backward()

    assert grad(x).item() == pytest.approx(expected)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_zero_base_exponent_derivative(exponent: float) -> None:
    p = Tensor(exponent, requires_grad=True)

    with np.errstate(all="raise"):
        y = 0.0**p
        assert isinstance(y, Tensor)
        y.backward()

    assert grad(p).item() == 0.0


def test_negative_base_tracked_exponent() -> None:
    x = Tensor(-2.0, requires_grad=True)
    p = Tensor(2.0, requires_grad=True)
    y = x**p

    assert isinstance(y, Tensor)

    with pytest.warns(RuntimeWarning, match="invalid value encountered in log"):
        y.backward()

    assert grad(x).item() == -4
    assert np.isnan(grad(p).item())


def test_power_domain_failure_preserves_gradients() -> None:
    x = Tensor(-2.0, requires_grad=True)
    p = Tensor(2.0, requires_grad=True)

    x.backward()

    y = x**p
    assert isinstance(y, Tensor)

    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        y.backward()

    assert grad(x).item() == 1
    assert p.grad is None


def test_division_zero() -> None:
    x = Tensor(0.0, requires_grad=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        y = 2.0 / x
        assert isinstance(y, Tensor)
        y.backward()

    assert np.isposinf(y.item())
    assert np.isneginf(grad(x).item())


def test_division_avoids_denominator_square_overflow() -> None:
    x = Tensor(1e20, dtype=np.float32, requires_grad=True)

    with np.errstate(over="raise"):
        y = 1e20 / x
        assert isinstance(y, Tensor)
        y.backward()

    assert grad(x).item() == pytest.approx(-1e-20, rel=1e-6, abs=0)


def test_mixed_dtype_power() -> None:
    x = Tensor([2.0], dtype=np.float32, requires_grad=True)
    p = Tensor([3.0], dtype=np.float64, requires_grad=True)
    y = x**p

    assert isinstance(y, Tensor)
    y.backward(Tensor([2.0], dtype=np.float64))

    assert grad(x).dtype == x.dtype and grad(p).dtype == p.dtype
    assert grad(x).item() == 24
    assert grad(p).item() == pytest.approx(16 * np.log(2))


def test_repeated_operand_division() -> None:
    x = Tensor(2.0, requires_grad=True)
    y = x / x

    assert isinstance(y, Tensor)

    y.backward()
    y.backward()

    assert grad(x).item() == 0


def test_unknown_pullback() -> None:
    with pytest.raises(NotImplementedError, match="maximum"):
        binary_pullback(np.maximum, 1.0, 2.0, Tensor(2.0).numpy(), wrt_left=True)
