from collections.abc import Callable

import numpy as np
import pytest
from tensorforge import Tensor


@pytest.mark.parametrize(
    ("shape", "expected_shape"),
    [((3, 2), (3, 2)), ((-1,), (6,)), ((2, -1), (2, 3)), ((1, 2, 3), (1, 2, 3))],
)
def test_reshape(shape: tuple[int, ...], expected_shape: tuple[int, ...]) -> None:
    tensor = Tensor([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    result = tensor.reshape(*shape)

    assert result.shape == expected_shape
    assert result.dtype == tensor.dtype
    np.testing.assert_array_equal(result.numpy().ravel(), [1, 2, 3, 4, 5, 6])
    assert tensor.shape == (2, 3)


@pytest.mark.parametrize("shape", [(4, 2), (-1, -1), (-2,), ()])
def test_invalid_reshape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Tensor([1, 2, 3, 4, 5, 6]).reshape(*shape)


def test_scalar_reshape() -> None:
    result = Tensor([7]).reshape()

    assert result.shape == ()
    assert result.item() == 7
    assert result.reshape(1).shape == (1,)


def test_empty_reshape() -> None:
    tensor = Tensor(np.empty((0, 3), dtype=np.float32))

    assert tensor.reshape(3, 0).shape == (3, 0)
    assert tensor.reshape(-1).shape == (0,)

    with pytest.raises(ValueError):
        tensor.reshape(0, -1)


@pytest.mark.parametrize("axes", [(), (1, 0), (-1, -2)])
def test_transpose(axes: tuple[int, ...]) -> None:
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])
    result = tensor.transpose(*axes)

    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result.numpy(), [[1, 4], [2, 5], [3, 6]])
    assert result.numpy().flags.c_contiguous


@pytest.mark.parametrize("axes", [(0,), (0, 0), (0, 2), (-3, 0)])
def test_invalid_transpose(axes: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Tensor([[1, 2]]).transpose(*axes)


def test_transpose_property() -> None:
    tensor = Tensor(np.arange(24).reshape(2, 3, 4))

    assert tensor.T.shape == (4, 3, 2)
    np.testing.assert_array_equal(tensor.T.T.numpy(), tensor.numpy())
    assert Tensor(7).T.shape == ()
    assert Tensor([1, 2]).T.shape == (2,)


def test_axis_permutation() -> None:
    tensor = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    result = tensor.transpose(2, 0, 1)

    np.testing.assert_array_equal(result.numpy(), [[[1, 3], [5, 7]], [[2, 4], [6, 8]]])
    np.testing.assert_array_equal(result.transpose(1, 2, 0).numpy(), tensor.numpy())


@pytest.mark.parametrize("data", [np.array(7), np.array([[1, 2], [3, 4]]), np.empty((0, 3))])
def test_flatten(data: np.ndarray) -> None:
    result = Tensor(data).flatten()

    assert result.shape == (data.size,)
    np.testing.assert_array_equal(result.numpy(), data.ravel())


def test_flatten_transposed_tensor() -> None:
    result = Tensor([[1, 2, 3], [4, 5, 6]]).T.flatten()

    np.testing.assert_array_equal(result.numpy(), [1, 4, 2, 5, 3, 6])


@pytest.mark.parametrize(
    ("axis", "shape"),
    [(None, (3,)), (0, (3, 1)), (-1, (1, 3)), ((0, 2), (3,)), ((), (1, 3, 1))],
)
def test_squeeze(axis: int | tuple[int, ...] | None, shape: tuple[int, ...]) -> None:
    tensor = Tensor([[[1], [2], [3]]])
    result = tensor.squeeze(axis)

    assert result.shape == shape
    np.testing.assert_array_equal(result.numpy().ravel(), [1, 2, 3])


@pytest.mark.parametrize("axis", [1, 3, (0, 0)])
def test_invalid_squeeze(axis: int | tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Tensor([[[1], [2], [3]]]).squeeze(axis)


def test_squeeze_scalar_and_empty() -> None:
    assert Tensor(7).squeeze().shape == ()
    assert Tensor([[7]]).squeeze().shape == ()
    assert Tensor(np.empty((1, 0, 1))).squeeze().shape == (0,)


@pytest.mark.parametrize(
    ("axis", "shape"),
    [
        (0, (1, 2, 3)),
        (1, (2, 1, 3)),
        (2, (2, 3, 1)),
        (-1, (2, 3, 1)),
        (-3, (1, 2, 3)),
    ],
)
def test_unsqueeze(axis: int, shape: tuple[int, ...]) -> None:
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])
    result = tensor.unsqueeze(axis)

    assert result.shape == shape
    np.testing.assert_array_equal(result.squeeze(axis).numpy(), tensor.numpy())


@pytest.mark.parametrize("axis", [3, -4])
def test_invalid_unsqueeze(axis: int) -> None:
    with pytest.raises(ValueError):
        Tensor([[1, 2]]).unsqueeze(axis)


def test_unsqueeze_scalar() -> None:
    assert Tensor(7).unsqueeze(0).shape == (1,)
    assert Tensor(7).unsqueeze(-1).item() == 7


@pytest.mark.parametrize(
    "transform",
    [
        lambda x: x.reshape(3, 2),
        lambda x: x.transpose(2, 1, 0),
        lambda x: x.T,
        lambda x: x.flatten(),
        lambda x: x.squeeze(),
        lambda x: x.unsqueeze(0),
    ],
)
def test_transform_storage_ownership(transform: Callable[[Tensor], Tensor]) -> None:
    tensor = Tensor(np.arange(6, dtype=np.int16).reshape(1, 2, 3))
    result = transform(tensor)

    assert result is not tensor
    assert result.dtype == tensor.dtype
    assert result.size == tensor.size
    assert result.nbytes == tensor.nbytes
    assert result._data.flags.c_contiguous
    assert result._data.flags.owndata
    assert not np.shares_memory(tensor._data, result._data)

    np.testing.assert_array_equal(tensor.numpy(), np.arange(6).reshape(1, 2, 3))
