import operator
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import ArrayLike
from tensorforge import Tensor


@pytest.mark.parametrize(
    ("name", "total", "rows", "columns"),
    [
        ("sum", 21, [6, 15], [5, 7, 9]),
        ("mean", 3.5, [2, 5], [2.5, 3.5, 4.5]),
        ("max", 6, [3, 6], [4, 5, 6]),
        ("min", 1, [1, 4], [1, 2, 3]),
    ],
)
def test_reduction_values(name: str, total: float, rows: list[float], columns: list[float]) -> None:
    tensor = Tensor([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    reduce = getattr(tensor, name)

    assert reduce().shape == ()
    assert reduce().item() == total
    assert reduce(axis=1).shape == (2,)
    np.testing.assert_array_equal(reduce(axis=-1).numpy(), rows)
    np.testing.assert_array_equal(reduce(axis=0).numpy(), columns)
    np.testing.assert_array_equal(reduce(axis=1, keepdims=True).numpy(), np.array(rows).reshape(2, 1))
    assert reduce(axis=(0, 1), keepdims=True).shape == (1, 1)
    assert reduce(axis=(1, 0)).item() == total
    assert reduce(axis=()).shape == tensor.shape
    np.testing.assert_array_equal(reduce(axis=()).numpy(), tensor.numpy())
    assert reduce().dtype == tensor.dtype
    np.testing.assert_array_equal(tensor.numpy(), [[1, 2, 3], [4, 5, 6]])


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("axis", [2, -3, (0, 0), (0, -2)])
def test_invalid_reduction_axes(name: str, axis: int | tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        getattr(Tensor([[1, 2]]), name)(axis=axis)


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
def test_scalar_reduction(name: str) -> None:
    reduce = getattr(Tensor(7), name)

    assert reduce().item() == 7
    assert reduce(keepdims=True).shape == ()
    assert reduce(axis=()).item() == 7

    with pytest.raises(ValueError):
        reduce(axis=0)


def test_sum_integer_promotion() -> None:
    tensor = Tensor([255, 1], dtype=np.uint8)
    result = tensor.sum()

    assert result.dtype == np.dtype(np.uintp)
    assert result.item() == 256


def test_mean_integer_promotion() -> None:
    result = Tensor([1, 2], dtype=np.int32).mean()

    assert result.dtype == np.dtype(np.float64)
    assert result.item() == 1.5


def test_boolean_reductions() -> None:
    tensor = Tensor([True, False, True])

    assert tensor.sum().dtype == np.dtype(np.intp)
    assert tensor.sum().item() == 2
    assert tensor.mean().item() == pytest.approx(2 / 3)
    assert tensor.max().item() is True
    assert tensor.min().item() is False


def test_empty_sum() -> None:
    result = Tensor(np.empty((2, 0), dtype=np.float32)).sum(axis=1)

    np.testing.assert_array_equal(result.numpy(), [0, 0])
    assert result.dtype == np.dtype(np.float32)


def test_empty_mean() -> None:
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"), np.errstate(invalid="ignore"):
        result = Tensor(np.empty((2, 0), dtype=np.float32)).mean(axis=1)

    np.testing.assert_array_equal(result.numpy(), [np.nan, np.nan])


@pytest.mark.parametrize("name", ["max", "min"])
def test_empty_extrema(name: str) -> None:
    with pytest.raises(ValueError):
        getattr(Tensor(np.empty((2, 0))), name)(axis=1)


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
def test_nan_propagation(name: str) -> None:
    result = getattr(Tensor([1.0, np.nan]), name)()

    assert np.isnan(result.item())


def test_reduction_ownership() -> None:
    tensor = Tensor([[1, 2], [3, 4]])
    result = tensor.sum(axis=())

    assert result is not tensor
    assert result._data.flags.owndata
    assert not np.shares_memory(result._data, tensor._data)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 2, 3], [4, 5, 6], 32),
        ([[1, 2], [3, 4]], [5, 6], [17, 39]),
        ([1, 2], [[3, 4], [5, 6]], [13, 16]),
        ([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]], [[58, 64], [139, 154]]),
    ],
)
def test_matmul(left: ArrayLike, right: ArrayLike, expected: ArrayLike) -> None:
    a, b = Tensor(left), Tensor(right)
    result = a @ b

    assert isinstance(result, Tensor)
    np.testing.assert_array_equal(result.numpy(), expected)
    np.testing.assert_array_equal(a.matmul(b).numpy(), expected)
    np.testing.assert_array_equal(a.numpy(), left)
    np.testing.assert_array_equal(b.numpy(), right)
    assert result._data.flags.owndata
    assert not np.shares_memory(result._data, a._data)
    assert not np.shares_memory(result._data, b._data)


def test_batched_matmul() -> None:
    a = Tensor([[[1, 2]], [[3, 4]]])
    b = Tensor([[[5], [6]]])
    result = a.matmul(b)

    assert result.shape == (2, 1, 1)
    np.testing.assert_array_equal(result.numpy(), [[[17]], [[39]]])


def test_empty_matmul() -> None:
    result = Tensor(np.empty((2, 0), dtype=np.float32)).matmul(Tensor(np.empty((0, 3), dtype=np.float32)))

    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result.numpy(), np.zeros((2, 3)))


def test_matmul_promotion() -> None:
    result = Tensor([[2]], dtype=np.int32).matmul(Tensor([[0.5]], dtype=np.float32))

    assert result.dtype == np.dtype(np.float64)
    assert result.item() == 1.0


def test_boolean_matmul() -> None:
    result = Tensor([True, False]).matmul(Tensor([True, True]))

    assert result.dtype == np.dtype(np.bool_)
    assert result.item() is True


@pytest.mark.parametrize("left_shape,right_shape", [((2, 3), (2, 2)), ((), (2,)), ((2, 1, 2), (3, 2, 1))])
def test_invalid_matmul_shapes(left_shape: tuple[int, ...], right_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Tensor(np.zeros(left_shape)).matmul(Tensor(np.zeros(right_shape)))


@pytest.mark.parametrize("other", [2, [1, 2], np.array([1, 2])])
def test_invalid_matmul_operand(other: object) -> None:
    tensor = Tensor([1, 2])

    with pytest.raises(TypeError):
        operator.matmul(tensor, other)

    with pytest.raises(TypeError):
        operator.matmul(other, tensor)


@pytest.mark.parametrize("op", [Tensor.matmul])
def test_invalid_named_matmul_operand(op: Callable[..., Tensor]) -> None:
    with pytest.raises(TypeError, match="requires another Tensor"):
        op(Tensor([1, 2]), 2)


def test_reflected_matmul_order() -> None:
    a = Tensor([[1, 2], [0, 1]])
    b = Tensor([[2, 0], [1, 2]])
    result = a.__rmatmul__(b)

    assert isinstance(result, Tensor)
    np.testing.assert_array_equal(result.numpy(), [[2, 4], [1, 4]])
