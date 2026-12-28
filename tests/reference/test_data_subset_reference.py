import numpy as np
import torch
from tensorforge import Tensor
from tensorforge.data import Subset, TensorDataset
from torch.utils.data import Subset as TorchSubset
from torch.utils.data import TensorDataset as TorchDataset


def test_nested_subset_matches_torch() -> None:
    data = np.arange(12.0).reshape(4, 3)

    x = Tensor(data, requires_grad=True)

    y = torch.tensor(data, requires_grad=True)

    outer = [3, 0, 2]
    inner = [2, 1, 2]

    a = Subset(
        Subset(TensorDataset(x), outer),
        inner,
    )

    b = TorchSubset(
        TorchSubset(TorchDataset(y), outer),
        inner,
    )

    assert len(a) == len(b)

    for i in range(len(a)):
        (actual,) = a[i]
        (expected,) = b[i]

        np.testing.assert_array_equal(
            actual.numpy(),
            expected.detach().numpy(),
        )

        actual.sum().backward()
        expected.sum().backward()

    assert x.grad is not None
    assert y.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        y.grad.numpy(),
    )
