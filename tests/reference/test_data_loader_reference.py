import numpy as np
import pytest
import torch
from tensorforge import Tensor
from tensorforge.data import DataLoader, TensorDataset
from torch.utils.data import DataLoader as TorchLoader
from torch.utils.data import TensorDataset as TorchDataset


@pytest.mark.parametrize("size", [1, 2, 8])
@pytest.mark.parametrize("drop", [False, True])
def test_loader_matches_torch(
    size: int,
    drop: bool,
) -> None:
    x = np.arange(
        15,
        dtype=np.float32,
    ).reshape(5, 3)

    y = np.arange(5, dtype=np.int64)

    actual = DataLoader(
        TensorDataset(
            Tensor(x),
            Tensor(y),
        ),
        size,
        drop_last=drop,
    )

    expected = TorchLoader(
        TorchDataset(
            torch.from_numpy(x),
            torch.from_numpy(y),
        ),
        size,
        drop_last=drop,
    )

    assert len(actual) == len(expected)

    for batch, reference in zip(actual, expected, strict=True):
        for value, target in zip(batch, reference, strict=True):
            np.testing.assert_array_equal(
                value.numpy(),
                target.numpy(),
                strict=True,
            )
