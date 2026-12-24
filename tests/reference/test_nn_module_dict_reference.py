import numpy as np
import pytest
import torch
from tensorforge import Tensor, nn


@pytest.mark.parametrize(
    "task",
    ["classes", "box"],
)
def test_routing(task: str) -> None:
    rng = np.random.default_rng(743)

    sizes = {
        "classes": 5,
        "box": 4,
    }

    heads = nn.ModuleDict({k: nn.Linear(3, n, dtype=np.float64) for k, n in sizes.items()})

    ref = torch.nn.ModuleDict({k: torch.nn.Linear(3, n, dtype=torch.float64) for k, n in sizes.items()})

    state = {k: rng.normal(size=v.shape) for k, v in heads.state_dict().items()}

    heads.load_state_dict({k: Tensor(v) for k, v in state.items()})

    ref.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})

    data = rng.normal(size=(2, 3))

    x = Tensor(data, requires_grad=True)
    t = torch.tensor(data, requires_grad=True)

    y = heads[task](x)
    v = ref[task](t)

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
        heads.named_parameters(),
        ref.named_parameters(),
        strict=True,
    ):
        assert name == key

        if name.startswith(task + "."):
            assert p.grad is not None
            assert q.grad is not None

            np.testing.assert_allclose(
                p.grad.numpy(),
                q.grad.numpy(),
                atol=1e-12,
                rtol=1e-12,
            )

        else:
            assert p.grad is None
            assert q.grad is None
