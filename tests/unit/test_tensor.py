import numpy as np
import pytest
from numpy.typing import ArrayLike, DTypeLike
from tensorforge import Tensor


@pytest.mark.parametrize(
    ("data", "shape", "size"),
    [
        (5, (), 1),
        ([1, 2, 3], (3,), 3),
        ([[1, 2], [3, 4]], (2, 2), 4),
        ([[[1, 2]]], (1, 1, 2), 2),
        ([], (0,), 0),
        ([[], []], (2, 0), 0),
    ],
)
def test_tensor_metadata(data: ArrayLike, shape: tuple[int, ...], size: int) -> None:
    tensor = Tensor(data)

    assert tensor.shape == shape
    assert tensor.ndim == len(shape)
    assert tensor.size == size
    assert tensor.device == "cpu"
    assert tensor.nbytes == size * tensor.dtype.itemsize
    np.testing.assert_array_equal(tensor.numpy(), np.asarray(data))


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.ulonglong,
        np.float16,
        np.float32,
        np.float64,
    ],
)
def test_supported_dtypes(dtype: DTypeLike) -> None:
    source = np.array([0, 1], dtype=dtype)
    tensor = Tensor(source)

    assert tensor.dtype == source.dtype
    np.testing.assert_array_equal(tensor.numpy(), source)


def test_explicit_dtype() -> None:
    tensor = Tensor([1, 2], dtype=np.float32)

    assert tensor.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(tensor.numpy(), np.array([1, 2], dtype=np.float32))


def test_input_storage_is_independent() -> None:
    source = np.array([1, 2, 3])
    tensor = Tensor(source)
    source[0] = 99

    np.testing.assert_array_equal(tensor.numpy(), [1, 2, 3])


def test_numpy_returns_independent_copies() -> None:
    tensor = Tensor([1, 2, 3])
    exported = tensor.numpy()
    exported[0] = 99

    np.testing.assert_array_equal(tensor.numpy(), [1, 2, 3])
    assert not np.shares_memory(exported, tensor.numpy())


def test_noncontiguous_input() -> None:
    source = np.arange(12).reshape(3, 4).T
    assert not source.flags.c_contiguous

    tensor = Tensor(source)
    exported = tensor.numpy()

    assert exported.flags.c_contiguous
    np.testing.assert_array_equal(exported, source)


@pytest.mark.parametrize("data", ["text", [1, "2"], [1 + 2j], np.array([1], dtype=object)])
def test_unsupported_input(data: ArrayLike) -> None:
    with pytest.raises(TypeError, match="Unsupported tensor dtype"):
        Tensor(data)


def test_unsupported_source_is_not_coerced() -> None:
    with pytest.raises(TypeError, match="Unsupported tensor dtype"):
        Tensor(["1", "2"], dtype=np.float32)


@pytest.mark.parametrize("dtype", [np.complex64, np.str_, np.object_])
def test_unsupported_target_dtype(dtype: DTypeLike) -> None:
    with pytest.raises(TypeError, match="Unsupported tensor dtype"):
        Tensor([1, 2], dtype=dtype)


def test_ragged_input() -> None:
    with pytest.raises(ValueError):
        Tensor([[1, 2], [3]])


@pytest.mark.parametrize("data", [5, [5], [[5]], 2.5, True])
def test_item(data: ArrayLike) -> None:
    tensor = Tensor(data)
    expected = np.asarray(data).item()

    assert tensor.item() == expected
    assert type(tensor.item()) is type(expected)


@pytest.mark.parametrize("data", [[], [1, 2]])
def test_item_requires_one_element(data: ArrayLike) -> None:
    with pytest.raises(ValueError, match="exactly one element"):
        Tensor(data).item()
