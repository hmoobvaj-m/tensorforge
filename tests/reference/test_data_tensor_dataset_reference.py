import numpy as np
import pytest
import torch
from tensorforge import Tensor
from tensorforge.data import TensorDataset
from torch.utils.data import TensorDataset as TorchDataset


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("index", [0, 1, -1])
def test_sample_and_gradient(dtype: type, index: int) -> None:
    values = np.arange(
        24,
        dtype=dtype,
    ).reshape(3, 2, 4)

    labels = np.array(
        [2, 1, 0],
        dtype=np.int64,
    )

    x = Tensor(values, requires_grad=True)

    base = torch.tensor(values, requires_grad=True)

    ds = TensorDataset(
        x,
        Tensor(labels),
    )

    ref = TorchDataset(
        base,
        torch.tensor(labels),
    )

    assert len(ds) == len(ref)

    sample, label = ds[index]

    expected, target = ref[index]

    np.testing.assert_array_equal(
        sample.numpy(),
        expected.detach().numpy(),
    )

    assert label.item() == target.item()

    (sample**2).sum().backward()

    (expected**2).sum().backward()

    assert x.grad is not None
    assert base.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        base.grad.numpy(),
    )
