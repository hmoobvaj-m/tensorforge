import numpy as np
import pytest
import tensorforge as tf


@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.float16, np.float32, np.float64])
def test_index_dtype(dtype: type) -> None:
    x = tf.Tensor([0, 1], dtype=dtype)

    y = x[np.int64(-1)]

    assert isinstance(y, tf.Tensor)
    assert y.shape == ()
    assert y.dtype == x.dtype
    assert y.item() == 1
    assert not y.requires_grad


@pytest.mark.parametrize(
    "key",
    [
        True,
        np.bool_(False),
        1.5,
        [1],
        np.array(0),
        (0, [1]),
        slice(True),
    ],
)
def test_unsupported_indices(key: object) -> None:
    with pytest.raises(TypeError):
        _ = tf.Tensor([[1]])[key]


@pytest.mark.parametrize("key", [2, -3, (0, 0), (..., ...)])
def test_invalid_positions(key: object) -> None:
    with pytest.raises(IndexError):
        _ = tf.Tensor([1, 2])[key]


def test_zero_step() -> None:
    with pytest.raises(ValueError):
        _ = tf.Tensor([1, 2])[::0]


def test_reverse_crop() -> None:
    x = tf.Tensor(
        np.arange(12.0).reshape(3, 4),
        requires_grad=True,
    )

    y = x[::-2, None, 1:4:2]

    np.testing.assert_array_equal(
        y.numpy(),
        [[[9, 11]], [[1, 3]]],
    )

    y.backward(tf.Tensor([[[1.0, 2.0]], [[3.0, 4.0]]]))

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [
            [0, 3, 0, 4],
            [0, 0, 0, 0],
            [0, 1, 0, 2],
        ],
    )


def test_overlapping_paths() -> None:
    x = tf.Tensor([1.0, 2.0, 3.0], requires_grad=True)

    loss = x[:2].sum() + 2 * x[1:].sum() + x[1]

    loss.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [1, 4, 2],
    )


def test_scalar_and_empty_tuple() -> None:
    x = tf.Tensor(2.0, requires_grad=True)

    x[()][..., None].sum().backward()

    assert x.grad is not None
    assert x.grad.item() == 1.0


def test_storage_and_version() -> None:
    p = tf.nn.Parameter([1.0, 2.0])

    y = p[:]

    with tf.no_grad():
        assert not p[0].requires_grad

    tf.nn.init.zeros_(p)

    np.testing.assert_array_equal(
        y.numpy(),
        [1, 2],
    )

    with pytest.raises(RuntimeError, match="changed after forward"):
        y.sum().backward()

    assert p.grad is None
