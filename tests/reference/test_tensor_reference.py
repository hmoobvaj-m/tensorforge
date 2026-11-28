import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from tensorforge import Tensor


@pytest.mark.parametrize(
    "source",
    [
        np.array(5, dtype=np.int64),
        np.array([1.0, -2.0], dtype=np.float32),
        np.array([[1, 2], [3, 4]], dtype=np.float64),
        np.array([True, False], dtype=np.bool_),
        np.empty((2, 0), dtype=np.float32),
    ],
)
def test_tensor_matches_pytorch(source: NDArray[np.generic]) -> None:
    tensor = Tensor(source)
    reference = torch.tensor(source, device="cpu")
    expected = reference.numpy()

    assert tensor.shape == tuple(reference.shape)
    assert tensor.ndim == reference.ndim
    assert tensor.size == reference.numel()
    assert tensor.dtype == expected.dtype
    assert tensor.nbytes == reference.numel() * reference.element_size()
    assert tensor.device == reference.device.type
    np.testing.assert_array_equal(tensor.numpy(), expected)
