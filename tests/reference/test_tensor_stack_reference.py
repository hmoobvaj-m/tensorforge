import numpy as np
import pytest
import torch
from tensorforge import Tensor, stack


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("shape", "axis"),
    [
        ((), 0),
        ((), -1),
        ((2, 0), 1),
        *[((2, 3), i) for i in range(-3, 3)],
    ],
)
def test_stack_matches_torch(
    dtype: type,
    shape: tuple[int, ...],
    axis: int,
) -> None:
    values = np.arange(
        int(np.prod(shape)),
        dtype=dtype,
    ).reshape(shape)

    x = Tensor(
        values,
        requires_grad=True,
    )

    ref = torch.tensor(
        values,
        requires_grad=True,
    )

    y = stack(
        [x, -x, x],
        axis,
    )

    expected = torch.stack(
        [ref, -ref, ref],
        dim=axis,
    )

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
    assert ref.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        ref.grad.numpy(),
    )
