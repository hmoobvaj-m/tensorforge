from collections import OrderedDict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


def test_empty() -> None:
    model = nn.Sequential()

    x = Tensor(3.0, requires_grad=True)

    assert model(x) is x
    assert len(model) == 0
    assert not model.state_dict()

    with pytest.raises(TypeError):
        model(3.0)


def test_order_and_indexing() -> None:
    a, b = nn.ReLU(), nn.Sigmoid()

    model = nn.Sequential(a, b)

    assert list(model) == [a, b]
    assert model[0] is a
    assert model[-1] is b

    assert model(Tensor(-2.0)).item() == 0.5

    assert list(dict(model.named_children())) == [
        "layer_0",
        "layer_1",
    ]


@pytest.mark.parametrize("index", [-3, 2])
def test_bounds(index: int) -> None:
    with pytest.raises(IndexError):
        nn.Sequential(nn.ReLU(), nn.Tanh())[index]


@pytest.mark.parametrize(
    "index",
    [True, 0.5, "0", slice(None)],
)
def test_index_type(index: Any) -> None:
    with pytest.raises(TypeError):
        nn.Sequential(nn.ReLU())[index]


def test_shared_weight() -> None:
    scale = nn.Linear(
        1,
        1,
        bias=False,
        dtype=np.float64,
    )

    scale.load_state_dict({"weight": Tensor([[2.0]])})

    model = nn.Sequential(scale, scale)

    assert list(model) == [scale, scale]

    assert list(model.parameters()) == [
        scale.weight,
    ]

    assert list(model.state_dict()) == [
        "layer_0.weight",
        "layer_1.weight",
    ]

    x = Tensor(
        [3.0],
        requires_grad=True,
    )

    y = model(x)

    assert y.item() == 12

    y.sum().backward()

    assert x.grad is not None
    assert x.grad.item() == 4

    assert scale.weight.grad is not None
    assert scale.weight.grad.item() == 12

    model.zero_grad()

    assert scale.weight.grad is None


def test_nested_checkpoint(tmp_path: Path) -> None:
    def build() -> nn.Sequential:
        block = nn.Sequential(
            nn.Linear(2, 3, dtype=np.float64),
            nn.Tanh(),
        )

        return nn.Sequential(
            OrderedDict(
                [
                    ("features", block),
                    ("head", nn.Linear(3, 1, dtype=np.float64)),
                ]
            )
        )

    model = build().eval()

    assert all(not node.training for node in model.modules())

    state = model.state_dict()

    assert list(state) == [
        "features.layer_0.weight",
        "features.layer_0.bias",
        "head.weight",
        "head.bias",
    ]

    path = tmp_path / "model.safetensors"

    tf.save(state, path)

    restored = build()

    restored.load_state_dict(tf.load(path))

    x = Tensor([[0.25, -1.0]])

    with tf.no_grad():
        np.testing.assert_array_equal(
            restored(x).numpy(),
            model(x).numpy(),
        )


def test_registry_changes() -> None:
    model = nn.Sequential(
        {
            "first": nn.ReLU(),
            "last": nn.Tanh(),
        }
    )

    replacement = nn.Sigmoid()

    model.add_module("first", replacement)

    assert model[0] is replacement

    with pytest.raises(TypeError):
        model.add_module("first", None)

    with pytest.raises(ValueError):
        model.add_module("loop", model)

    assert model[0] is replacement

    delattr(model, "first")

    assert len(model) == 1
    assert isinstance(model[0], nn.Tanh)


@pytest.mark.parametrize(
    "name,error",
    [
        ("a.b", ValueError),
        ("0", ValueError),
        ("forward", AttributeError),
    ],
)
def test_invalid_name(
    name: str,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        nn.Sequential({name: nn.ReLU()})


@pytest.mark.parametrize(
    "bad",
    [
        None,
        2,
        [nn.ReLU()],
        {"a": None},
        {"a": 1},
    ],
)
def test_invalid_layer(bad: Any) -> None:
    with pytest.raises(TypeError):
        nn.Sequential(bad)


def test_invalid_output() -> None:
    class Broken(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return cast(Tensor, None)

    with pytest.raises(TypeError, match="return a Tensor"):
        nn.Sequential(Broken())(Tensor(1.0))
