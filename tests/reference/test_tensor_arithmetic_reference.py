import operator
from collections.abc import Callable

import numpy as np
import pytest
import torch
from tensorforge import Tensor


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_arithmetic_matches_pytorch(op: Callable[..., object], dtype: type[np.floating]) -> None:
    a = np.array([[1.5], [2.0]], dtype=dtype)
    b = np.array([1.0, 2.0, 3.0], dtype=dtype)
    actual = op(Tensor(a), Tensor(b))
    expected = op(torch.tensor(a), torch.tensor(b))

    assert isinstance(actual, Tensor)
    assert isinstance(expected, torch.Tensor)
    assert actual.shape == tuple(expected.shape)
    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-7)
