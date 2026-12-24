from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


def test_order() -> None:
    a, b, c = nn.ReLU(), nn.Sigmoid(), nn.Tanh()

    layers = nn.ModuleList()

    assert not layers

    assert layers.append(a).extend(x for x in (b, c)) is layers

    assert layers[-1] is c

    layers[-2] = a

    assert list(layers) == [a, a, c]

    del layers[0]

    assert list(layers) == [a, c]

    delattr(layers, "layer_0")

    assert layers[0] is c

    layers.append(b)

    assert list(dict(layers.named_children())) == [
        "layer_0",
        "layer_1",
    ]

    layers.label = "test"

    del layers.label


def test_shared() -> None:
    layer = nn.Linear(
        1,
        1,
        bias=False,
        dtype=np.float64,
    )

    layer.load_state_dict({"weight": Tensor([[2.0]])})

    layers = nn.ModuleList([layer])

    layers.extend(layers)

    assert list(layers.parameters()) == [layer.weight]

    assert list(layers.state_dict()) == [
        "layer_0.weight",
        "layer_1.weight",
    ]

    x = Tensor(
        [3.0],
        requires_grad=True,
    )

    y = x

    for block in layers:
        y = y + block(y)

    y.sum().backward()

    assert y.item() == 27

    assert x.grad is not None
    assert x.grad.item() == 9

    assert layer.weight.grad is not None
    assert layer.weight.grad.item() == 18

    layers.zero_grad()

    assert layer.weight.grad is None


@pytest.mark.parametrize(
    "bad",
    [None, 1, "x", Tensor(1)],
)
def test_rollback(bad: Any) -> None:
    original = nn.ReLU()

    layers = nn.ModuleList([original])

    with pytest.raises(TypeError):
        layers.extend(
            [
                nn.Tanh(),
                nn.SiLU(),
                bad,
            ]
        )

    with pytest.raises(TypeError):
        layers[0] = bad

    assert list(layers) == [original]

    layers.append(nn.Tanh())

    assert len(layers) == 2


def test_cycle_and_names() -> None:
    layers = nn.ModuleList()

    parent = nn.Sequential(layers)

    with pytest.raises(ValueError):
        layers.extend(
            [
                nn.ReLU(),
                parent,
            ]
        )

    assert not layers

    with pytest.raises(ValueError):
        layers.add_module("custom", nn.ReLU())

    with pytest.raises(NotImplementedError):
        layers(Tensor(1.0))


@pytest.mark.parametrize(
    "index,error",
    [
        (1, IndexError),
        (-2, IndexError),
        (True, TypeError),
        ("0", TypeError),
    ],
)
def test_index(
    index: Any,
    error: type[Exception],
) -> None:
    layers = nn.ModuleList([nn.ReLU()])

    with pytest.raises(error):
        layers[index]

    with pytest.raises(error):
        layers[index] = nn.SiLU()

    with pytest.raises(error):
        del layers[index]

    assert len(layers) == 1


def test_checkpoint(tmp_path: Path) -> None:
    layers = nn.ModuleList(
        [
            nn.ReLU(),
            nn.Linear(2, 3),
            nn.Linear(3, 1),
        ]
    )

    del layers[0]

    state = layers.state_dict()

    assert list(state) == [
        "layer_0.weight",
        "layer_0.bias",
        "layer_1.weight",
        "layer_1.bias",
    ]

    path = tmp_path / "layers.safetensors"

    tf.save(state, path)

    restored = nn.ModuleList(
        [
            nn.Linear(2, 3),
            nn.Linear(3, 1),
        ]
    ).eval()

    restored.load_state_dict(tf.load(path))

    assert all(not m.training for m in restored.modules())

    for key, value in restored.state_dict().items():
        np.testing.assert_array_equal(
            value.numpy(),
            state[key].numpy(),
            strict=True,
        )
