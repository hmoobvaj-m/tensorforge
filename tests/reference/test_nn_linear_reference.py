import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "shape",
    [
        (3,),
        (5, 3),
        (2, 4, 3),
        (0, 3),
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_linear(
    shape: tuple[int, ...],
    bias: bool,
) -> None:
    rng = np.random.default_rng(72)

    m = nn.Linear(
        3,
        2,
        bias,
        dtype=np.float64,
        generator=rng,
    )

    t = torch.nn.Linear(
        3,
        2,
        bias=bias,
        dtype=torch.float64,
    )

    t.load_state_dict({k: torch.from_numpy(v.numpy()) for k, v in m.state_dict().items()})

    x = Tensor(
        rng.normal(size=shape),
        requires_grad=True,
    )

    u = torch.tensor(
        x.numpy(),
        requires_grad=True,
    )

    y, v = m(x), t(u)

    np.testing.assert_allclose(
        y.numpy(),
        v.detach().numpy(),
        atol=1e-12,
    )

    seed = rng.normal(size=y.shape)

    y.backward(Tensor(seed))

    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert u.grad is not None

    np.testing.assert_allclose(
        x.grad.numpy(),
        u.grad.numpy(),
        atol=1e-12,
    )

    for name, p in m.named_parameters():
        grad = t.get_parameter(name).grad

        assert p.grad is not None
        assert grad is not None

        np.testing.assert_allclose(
            p.grad.numpy(),
            grad.numpy(),
            atol=1e-12,
        )
