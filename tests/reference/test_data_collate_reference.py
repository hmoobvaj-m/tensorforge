from typing import Any

import numpy as np
import pytest
import torch
from tensorforge import Tensor
from tensorforge.data import default_collate
from torch.utils.data import default_collate as torch_collate


@pytest.mark.parametrize(
    "value",
    [
        1,
        True,
        2.5,
        np.float32(1),
        np.arange(6, dtype=np.int16).reshape(2, 3),
    ],
)
def test_numeric(value: Any) -> None:
    rows = [value, value]

    actual = default_collate(rows).numpy()
    expected = torch_collate(rows).numpy()

    np.testing.assert_array_equal(
        actual,
        expected,
        strict=True,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nested_gradients(dtype: type) -> None:
    values = np.arange(
        6,
        dtype=dtype,
    ).reshape(2, 3)

    x = Tensor(
        values,
        requires_grad=True,
    )

    ref = torch.tensor(
        values,
        requires_grad=True,
    )

    ids = [1, 0, 1]

    actual = default_collate(
        [
            {
                "x": x[i],
                "name": str(i),
            }
            for i in ids
        ]
    )

    expected = torch_collate(
        [
            {
                "x": ref[i],
                "name": str(i),
            }
            for i in ids
        ]
    )

    assert actual["name"] == expected["name"]

    np.testing.assert_array_equal(
        actual["x"].numpy(),
        expected["x"].detach().numpy(),
    )

    (actual["x"] ** 2).sum().backward()
    (expected["x"] ** 2).sum().backward()

    assert x.grad is not None
    assert ref.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        ref.grad.numpy(),
    )
