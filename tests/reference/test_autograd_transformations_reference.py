from collections.abc import Callable

import numpy as np
import pytest
import torch
from numpy.typing import DTypeLike
from tensorforge import Tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("transform", "reference"),
    [
        (lambda x: x.reshape(6, -1), lambda x: x.reshape(6, -1)),
        (lambda x: x.flatten(), lambda x: x.flatten()),
        (lambda x: x.T, lambda x: x.permute(2, 1, 0)),
        (lambda x: x.transpose(), lambda x: x.permute(2, 1, 0)),
        (lambda x: x.transpose(-1, 0, 1), lambda x: x.permute(2, 0, 1)),
        (lambda x: x.transpose(1, 2, 0), lambda x: x.permute(1, 2, 0)),
        (lambda x: x.unsqueeze(0), lambda x: x.unsqueeze(0)),
        (lambda x: x.unsqueeze(-1), lambda x: x.unsqueeze(-1)),
        (lambda x: x.unsqueeze(1).squeeze(), lambda x: x.unsqueeze(1).squeeze()),
        (lambda x: x.unsqueeze(2).squeeze(-2), lambda x: x.unsqueeze(2).squeeze(-2)),
        (lambda x: x.T.reshape(4, 6), lambda x: x.permute(2, 1, 0).reshape(4, 6)),
        (lambda x: x.flatten() ** 2, lambda x: x.flatten() ** 2),
        (
            lambda x: x.transpose(2, 0, 1).unsqueeze(0).flatten(),
            lambda x: x.permute(2, 0, 1).unsqueeze(0).flatten(),
        ),
    ],
)
def test_transform_gradient(
    dtype: DTypeLike, transform: Callable[[Tensor], Tensor], reference: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    data = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    x = Tensor(data, requires_grad=True)
    original = torch.tensor(data, requires_grad=True)
    y = transform(x)
    expected = reference(original)
    np.testing.assert_array_equal(y.numpy(), expected.detach().numpy(), strict=True)
    seed = np.arange(1, 25, dtype=dtype).reshape(y.shape)
    y.backward(Tensor(seed))
    expected.backward(torch.tensor(seed))
    assert x.grad is not None and original.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), original.grad.numpy(), strict=True)
