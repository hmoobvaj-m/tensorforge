from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import Tensor


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "key",
    [
        1,
        -1,
        (0, 1, 2),
        (..., 1),
        (None, 1, slice(None), None),
        (slice(None), slice(1, 3), slice(None, None, 2)),
        slice(1, 1),
    ],
)
def test_indexing_matches_torch(dtype: type, key: Any) -> None:
    values = np.arange(24, dtype=dtype).reshape(2, 3, 4)

    x = Tensor(values, requires_grad=True)

    base = torch.tensor(values, requires_grad=True)

    y = x[key]
    expected = base[key]

    np.testing.assert_array_equal(
        y.numpy(),
        expected.detach().numpy(),
    )

    seed = np.arange(
        1,
        y.size + 1,
        dtype=dtype,
    ).reshape(y.shape)

    y.backward(Tensor(seed))

    expected.backward(torch.tensor(seed))

    assert x.grad is not None
    assert base.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        base.grad.numpy(),
    )
