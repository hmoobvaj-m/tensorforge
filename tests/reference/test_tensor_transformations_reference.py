from collections.abc import Callable

import numpy as np
import pytest
import torch
from tensorforge import Tensor


@pytest.mark.parametrize(
    ("transform", "reference"),
    [
        (lambda x: x.reshape(2, -1), lambda x: x.reshape(2, -1)),
        (lambda x: x.transpose(2, 0, 1), lambda x: x.permute(2, 0, 1)),
        (lambda x: x.T, lambda x: x.permute(2, 1, 0)),
        (lambda x: x.flatten(), lambda x: x.flatten()),
        (lambda x: x.squeeze(), lambda x: x.squeeze()),
        (lambda x: x.squeeze(0), lambda x: x.squeeze(0)),
        (lambda x: x.unsqueeze(0), lambda x: x.unsqueeze(0)),
        (lambda x: x.unsqueeze(-1), lambda x: x.unsqueeze(-1)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_transform_matches_pytorch(
    transform: Callable[[Tensor], Tensor],
    reference: Callable[[torch.Tensor], torch.Tensor],
    dtype: type[np.generic],
) -> None:
    data = np.arange(6, dtype=dtype).reshape(1, 2, 3)
    actual = transform(Tensor(data))
    expected = reference(torch.tensor(data)).numpy()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.numpy(), expected)
