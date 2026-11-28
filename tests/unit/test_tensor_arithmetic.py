import operator
from collections.abc import Callable

import numpy as np
import pytest
from tensorforge import Tensor


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (operator.add, [4, 6]),
        (operator.sub, [-2, -2]),
        (operator.mul, [3, 8]),
        (operator.truediv, [1 / 3, 0.5]),
        (operator.pow, [1, 16]),
    ],
)
def test_binary_operations(op: Callable[..., object], expected: list[float]) -> None:
    a, b = Tensor([1.0, 2.0]), Tensor([3.0, 4.0])
    result = op(a, b)

    assert isinstance(result, Tensor)
    np.testing.assert_allclose(result.numpy(), expected)
    np.testing.assert_array_equal(a.numpy(), [1, 2])
    np.testing.assert_array_equal(b.numpy(), [3, 4])
    assert result is not a and result is not b


@pytest.mark.parametrize(
    ("op", "forward", "reverse"),
    [
        (operator.add, [3, 6], [3, 6]),
        (operator.sub, [-1, 2], [1, -2]),
        (operator.mul, [2, 8], [2, 8]),
        (operator.truediv, [0.5, 2], [2, 0.5]),
        (operator.pow, [1, 16], [2, 16]),
    ],
)
@pytest.mark.parametrize("scalar", [2, 2.0, np.float32(2), np.int64(2)])
def test_scalar_operations(
    op: Callable[..., object], forward: list[float], reverse: list[float], scalar: object
) -> None:
    tensor = Tensor([1.0, 4.0])
    direct, reflected = op(tensor, scalar), op(scalar, tensor)

    assert isinstance(direct, Tensor)
    assert isinstance(reflected, Tensor)
    np.testing.assert_allclose(direct.numpy(), forward)
    np.testing.assert_allclose(reflected.numpy(), reverse)


def test_negation() -> None:
    tensor = Tensor([-1.0, 0.0, 2.0])
    result = -tensor

    np.testing.assert_array_equal(result.numpy(), [1, 0, -2])
    np.testing.assert_array_equal(tensor.numpy(), [-1, 0, 2])


def test_broadcasting() -> None:
    result = Tensor([[1], [2]]) + Tensor([10, 20, 30])

    assert isinstance(result, Tensor)
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result.numpy(), [[11, 21, 31], [12, 22, 32]])


def test_incompatible_shapes() -> None:
    with pytest.raises(ValueError):
        operator.add(Tensor([1, 2]), Tensor([1, 2, 3]))


def test_empty_tensor() -> None:
    result = Tensor(np.empty((0, 3), dtype=np.float32)) + 1

    assert isinstance(result, Tensor)
    assert result.shape == (0, 3)
    assert result.dtype == np.dtype(np.float32)


def test_zero_dimensional_tensor() -> None:
    result = Tensor(2) * Tensor(3)

    assert isinstance(result, Tensor)
    assert result.shape == ()
    assert result.item() == 6


def test_python_scalar_promotion() -> None:
    result = Tensor([1], dtype=np.float32) + 0.5

    assert isinstance(result, Tensor)
    assert result.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(result.numpy(), [1.5])


def test_mixed_dtype_promotion() -> None:
    result = Tensor([1], dtype=np.int32) + Tensor([0.5], dtype=np.float32)

    assert isinstance(result, Tensor)
    assert result.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(result.numpy(), [1.5])


def test_integer_division() -> None:
    result = Tensor([1, 3], dtype=np.int32) / 2

    assert isinstance(result, Tensor)
    assert result.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(result.numpy(), [0.5, 1.5])


def test_division_by_zero() -> None:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = Tensor([1.0, 0.0, -1.0]) / 0.0

    assert isinstance(result, Tensor)
    np.testing.assert_array_equal(result.numpy(), [np.inf, np.nan, -np.inf])


def test_integer_overflow() -> None:
    result = Tensor([255], dtype=np.uint8) + 1

    assert isinstance(result, Tensor)
    assert result.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(result.numpy(), [0])


@pytest.mark.parametrize("operand", ["text", [1, 2], object(), 1j, np.complex64(1j), np.array([1, 2])])
def test_unsupported_operands(operand: object) -> None:
    with pytest.raises(TypeError):
        operator.add(Tensor([1, 2]), operand)


def test_numpy_array_left_operand() -> None:
    with pytest.raises(TypeError):
        operator.add(np.array([1, 2]), Tensor([1, 2]))


@pytest.mark.parametrize("op", [np.add])
def test_direct_numpy_ufunc_is_unsupported(op: Callable[..., object]) -> None:
    with pytest.raises(TypeError):
        op(Tensor([1, 2]), 1)


def test_reflected_dispatch() -> None:
    class ForeignOperand:
        def __radd__(self, other: object) -> str:
            return "reflected"

    assert operator.add(Tensor([1]), ForeignOperand()) == "reflected"


def test_negative_integer_exponent() -> None:
    with pytest.raises(ValueError):
        operator.pow(Tensor([2, 3]), -1)


def test_boolean_negation() -> None:
    with pytest.raises(TypeError):
        operator.neg(Tensor([True, False]))


def test_division_error_policy() -> None:
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        operator.truediv(Tensor([1.0]), 0.0)


def test_out_of_range_scalar() -> None:
    with pytest.raises(OverflowError):
        operator.add(Tensor([1], dtype=np.uint8), 256)
