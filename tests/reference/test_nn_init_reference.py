from typing import Literal

import numpy as np
import pytest
import torch
from tensorforge import nn


@pytest.mark.parametrize(
    "name",
    [
        "linear",
        "sigmoid",
        "conv1d",
        "conv2d",
        "conv3d",
        "tanh",
        "relu",
        "leaky_relu",
    ],
)
def test_gain(
    name: Literal[
        "linear",
        "sigmoid",
        "conv1d",
        "conv2d",
        "conv3d",
        "tanh",
        "relu",
        "leaky_relu",
    ],
) -> None:
    assert nn.init.calculate_gain(name) == pytest.approx(torch.nn.init.calculate_gain(name))


@pytest.mark.parametrize(
    "method",
    [
        "xavier_uniform_",
        "xavier_normal_",
        "kaiming_uniform_",
        "kaiming_normal_",
    ],
)
def test_statistics(method: str) -> None:
    shape = (128, 64, 3, 3)

    p = nn.Parameter(np.zeros(shape, dtype=np.float32))

    t = torch.empty(
        shape,
        dtype=torch.float32,
    )

    getattr(nn.init, method)(
        p,
        generator=np.random.default_rng(123),
    )

    getattr(torch.nn.init, method)(
        t,
        generator=torch.Generator().manual_seed(123),
    )

    assert float(p.numpy().var()) == pytest.approx(
        float(t.numpy().var()),
        rel=0.04,
    )
