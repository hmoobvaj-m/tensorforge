from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge.data import Dataset, TensorDataset


def test_public_api_and_single_tensor() -> None:
    x = tf.Tensor([4, 7])

    ds = tf.data.TensorDataset(x)

    assert isinstance(ds, Dataset)
    assert ds.tensors[0] is x
    assert len(ds) == 2
    assert isinstance(ds[0], tuple)

    assert [value.item() for (value,) in ds] == [4, 7]


def test_multiple_fields() -> None:
    x = tf.Tensor(np.arange(12, dtype=np.float32).reshape(2, 2, 3))

    y = tf.Tensor([2, 4], dtype=np.int64)

    mask = tf.Tensor([False, True])

    ds = TensorDataset(x, y, mask)

    image, label, valid = ds[-1]

    np.testing.assert_array_equal(
        image.numpy(),
        x.numpy()[1],
    )

    assert image.dtype == np.float32

    assert label.shape == ()
    assert label.item() == 4
    assert label.dtype == np.int64

    assert valid.dtype == np.bool_
    assert valid.item()


def test_empty_dataset() -> None:
    ds = TensorDataset(
        tf.Tensor(np.empty((0, 3))),
        tf.Tensor([]),
    )

    assert len(ds) == 0
    assert list(ds) == []

    with pytest.raises(IndexError):
        _ = ds[0]


@pytest.mark.parametrize(
    "args",
    [
        (),
        (tf.Tensor(1),),
        (tf.Tensor([1]), tf.Tensor(2)),
        (tf.Tensor([1]), tf.Tensor([1, 2])),
    ],
)
def test_invalid_shapes(args: tuple[tf.Tensor, ...]) -> None:
    with pytest.raises(ValueError):
        TensorDataset(*args)


@pytest.mark.parametrize("bad", [None, [1], np.array([1])])
def test_invalid_tensor(bad: Any) -> None:
    with pytest.raises(TypeError):
        TensorDataset(tf.Tensor([1]), bad)


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        1.5,
        slice(None),
        [0],
        (0, 1),
        None,
    ],
)
def test_invalid_index(bad: Any) -> None:
    with pytest.raises(TypeError):
        _ = TensorDataset(tf.Tensor([1]))[bad]


@pytest.mark.parametrize("index", [-3, 2])
def test_bounds(index: int) -> None:
    with pytest.raises(IndexError):
        _ = TensorDataset(tf.Tensor([1, 2]))[index]


def test_repeated_gradient_paths() -> None:
    x = tf.Tensor(
        [1.0, 2.0, 3.0],
        requires_grad=True,
    )

    ds = TensorDataset(x, x)

    a, b = ds[1]

    loss = a + 2 * b + ds[-2][0]

    loss.backward()

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        [0, 4, 0],
    )


def test_lazy_reads_and_version_checks() -> None:
    p = tf.nn.Parameter([3.0, 4.0])

    ds = TensorDataset(p)

    (old,) = ds[0]

    tf.nn.init.zeros_(p)

    with tf.no_grad():
        (current,) = ds[0]

    assert current.item() == 0
    assert not current.requires_grad
    assert old.item() == 3

    with pytest.raises(RuntimeError, match="changed after forward"):
        old.backward()
