import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("train_weight", [True, False])
def test_affine_parameters(
    dtype: type[np.floating],
    train_weight: bool,
) -> None:
    x = np.array(
        [[1, 2], [3, 4]],
        dtype=dtype,
    )

    w = np.array(
        [[0.5], [0.25]],
        dtype=dtype,
    )

    b = np.array([0.125], dtype=dtype)

    weight = nn.Parameter(
        w,
        requires_grad=train_weight,
    )

    bias = nn.Parameter(b)

    tw = torch.nn.Parameter(
        torch.tensor(w),
        requires_grad=train_weight,
    )

    tb = torch.nn.Parameter(torch.tensor(b))

    loss = ((Tensor(x) @ weight + bias) ** 2).mean()
    expected = ((torch.tensor(x) @ tw + tb) ** 2).mean()

    loss.backward(retain_graph=False)
    expected.backward()

    np.testing.assert_allclose(
        loss.item(),
        expected.item(),
    )

    for actual, ref in ((weight, tw), (bias, tb)):
        if ref.grad is None:
            assert actual.grad is None
        else:
            assert actual.grad is not None

            np.testing.assert_allclose(
                actual.grad.numpy(),
                ref.grad.numpy(),
                strict=True,
            )
