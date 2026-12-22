from contextlib import nullcontext

import numpy as np
import pytest
import tensorforge as tf
import torch
from tensorforge import nn


class Affine(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.weight = nn.Parameter(
            [
                [0.5],
                [0.25],
            ]
        )

        self.bias = nn.Parameter([0.125])

    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return x @ self.weight + self.bias


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("record", [True, False])
def test_affine(training: bool, record: bool) -> None:
    model = Affine().train(training)

    ref = torch.nn.Linear(
        2,
        1,
        dtype=torch.float64,
    ).train(training)

    with torch.no_grad():
        ref.weight.copy_(torch.tensor([[0.5, 0.25]]))
        ref.bias.fill_(0.125)

    x = tf.Tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    with nullcontext() if record else tf.no_grad(), torch.set_grad_enabled(record):
        y = model(x)
        expected = ref(torch.tensor(x.numpy()))

    assert model.training == ref.training == training
    assert y.requires_grad == expected.requires_grad == record

    np.testing.assert_allclose(
        y.numpy(),
        expected.detach().numpy(),
        strict=True,
    )

    if record:
        y.sum().backward(retain_graph=False)
        expected.sum().backward()

        assert model.weight.grad is not None
        assert ref.weight.grad is not None

        assert model.bias.grad is not None
        assert ref.bias.grad is not None

        np.testing.assert_allclose(
            model.weight.grad.numpy(),
            ref.weight.grad.numpy().T,
        )

        np.testing.assert_allclose(
            model.bias.grad.numpy(),
            ref.bias.grad.numpy(),
        )

    else:
        assert model.weight.grad is None
        assert model.bias.grad is None
