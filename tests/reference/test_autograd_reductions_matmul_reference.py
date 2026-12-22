import numpy as np
import pytest
import torch
from tensorforge import Tensor


@pytest.mark.parametrize("op", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("axis", [None, 0, -1, (0, -1), (2, 0)])
@pytest.mark.parametrize("keep", [False, True])
def test_reductions(
    op: str,
    axis: int | tuple[int, ...] | None,
    keep: bool,
) -> None:
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4) % 3

    x = Tensor(data, requires_grad=True)
    a = torch.tensor(data, requires_grad=True)

    y = getattr(x, op)(axis=axis, keepdims=keep)

    fn = {
        "sum": torch.sum,
        "mean": torch.mean,
        "max": torch.amax,
        "min": torch.amin,
    }[op]

    expected = fn(a, dim=axis, keepdim=keep)

    seed = np.arange(
        1,
        y.size + 1,
        dtype=np.float64,
    ).reshape(y.shape)

    y.backward(Tensor(seed))
    expected.backward(torch.tensor(seed))

    assert x.grad is not None and a.grad is not None

    np.testing.assert_allclose(
        x.grad.numpy(),
        a.grad.numpy(),
        strict=True,
    )


@pytest.mark.parametrize(
    ("sa", "sb"),
    [
        ((3,), (3,)),
        ((3,), (3, 4)),
        ((2, 3), (3,)),
        ((2, 3), (3, 4)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((2, 1, 3, 4), (1, 5, 4, 2)),
        ((2, 0), (0, 4)),
        ((0, 2, 3), (3, 4)),
    ],
)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        (True, True),
        (True, False),
        (False, True),
    ],
)
def test_matmul(
    sa: tuple[int, ...],
    sb: tuple[int, ...],
    left: bool,
    right: bool,
) -> None:
    rng = np.random.default_rng(54)

    a = rng.normal(size=sa)
    b = rng.normal(size=sb)

    x = Tensor(a, requires_grad=left)
    y = Tensor(b, requires_grad=right)

    p = torch.tensor(a, requires_grad=left)
    q = torch.tensor(b, requires_grad=right)

    out = x @ y

    seed = rng.normal(size=out.shape)

    out.backward(Tensor(seed))
    (p @ q).backward(torch.tensor(seed))

    for actual, expected in ((x, p), (y, q)):
        if expected.grad is None:
            assert actual.grad is None
        else:
            assert actual.grad is not None

            np.testing.assert_allclose(
                actual.grad.numpy(),
                expected.grad.numpy(),
                atol=1e-12,
                strict=True,
            )
