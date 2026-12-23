from collections import OrderedDict

import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "shape",
    [
        (3,),
        (4, 3),
        (2, 5, 3),
    ],
)
def test_matches_torch(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(741)

    model = nn.Sequential(
        {
            "proj": nn.Linear(3, 2, dtype=np.float64),
            "act": nn.Tanh(),
        }
    )

    reference = torch.nn.Sequential(
        OrderedDict(
            [
                (
                    "proj",
                    torch.nn.Linear(3, 2, dtype=torch.float64),
                ),
                ("act", torch.nn.Tanh()),
            ]
        )
    )

    state = {key: rng.normal(size=value.shape) for key, value in model.state_dict().items()}

    model.load_state_dict({k: Tensor(v) for k, v in state.items()})

    reference.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})

    data = rng.normal(size=shape)

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y = model(x)
    v = reference(t)

    seed = rng.normal(size=y.shape)

    y.backward(Tensor(seed))
    v.backward(torch.from_numpy(seed))

    assert x.grad is not None
    assert t.grad is not None

    np.testing.assert_allclose(
        y.numpy(),
        v.detach().numpy(),
        atol=1e-12,
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        t.grad.numpy(),
        atol=1e-12,
        rtol=1e-12,
    )

    for (name, p), (key, q) in zip(
        model.named_parameters(),
        reference.named_parameters(),
        strict=True,
    ):
        assert name == key
        assert p.grad is not None
        assert q.grad is not None

        np.testing.assert_allclose(
            p.grad.numpy(),
            q.grad.numpy(),
            atol=1e-12,
            rtol=1e-12,
        )
