from typing import Any, cast

import pytest
from tensorforge import Tensor, nn


class Model(nn.Module):
    scale: nn.Parameter | None

    def __init__(self) -> None:
        super().__init__()

        self.weight = nn.Parameter(2.0)
        self.bias: nn.Parameter | None = nn.Parameter(1.0)
        self.input = Tensor(3.0, requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        y = x * self.weight

        return y if self.bias is None else y + self.bias


def test_local_only() -> None:
    m = Model()

    m.child = Model()
    m.temp = m(m.input)

    assert list(m.parameters(recurse=False)) == [m.weight, m.bias]

    assert list(dict(m.named_parameters(recurse=False))) == [
        "weight",
        "bias",
    ]

    assert Model().weight is not m.weight


def test_slots_and_order() -> None:
    m = Model()

    m.register_parameter("scale", None)

    assert getattr(m, "scale", 0) is None

    m.bias = None

    assert list(m.parameters()) == [m.weight]

    m.scale = nn.Parameter(4.0, requires_grad=False)
    m.bias = nn.Parameter(2.0)

    assert list(m.parameters()) == [
        m.weight,
        m.bias,
        m.scale,
    ]

    m.weight = nn.Parameter(5.0)

    assert m(m.input).item() == 17

    del m.bias

    assert not hasattr(m, "bias")

    m.bias = nn.Parameter(3.0)

    assert list(m.parameters()) == [
        m.weight,
        m.scale,
        m.bias,
    ]

    del m.input


def test_shared_gradient() -> None:
    m = Model()

    m.bias = m.weight

    assert list(m.named_parameters()) == [
        ("weight", m.weight),
    ]

    assert list(m.named_parameters(remove_duplicate=False)) == [
        ("weight", m.weight),
        ("bias", m.weight),
    ]

    m(m.input).backward()

    assert m.weight.grad is not None
    assert m.weight.grad.item() == 4

    m.zero_grad()

    assert m.weight.grad is None
    assert m.input.grad is not None

    del m.weight

    assert list(dict(m.named_parameters())) == ["bias"]


@pytest.mark.parametrize(
    "name",
    [
        "",
        "a.b",
        "1x",
        "for",
        "_parameter_names",
        "a b",
    ],
)
def test_invalid_names(name: str) -> None:
    with pytest.raises(ValueError):
        Model().register_parameter(name, None)


@pytest.mark.parametrize(
    "name",
    [
        "training",
        "train",
        "forward",
        "input",
        "zero_grad",
    ],
)
def test_collisions(name: str) -> None:
    with pytest.raises(AttributeError):
        setattr(Model(), name, nn.Parameter(1.0))


def test_invalid_arguments() -> None:
    m = Model()

    old = m.weight

    with pytest.raises(TypeError):
        m.register_parameter(cast(Any, 1), None)

    with pytest.raises(TypeError):
        m.weight = cast(Any, Tensor(3.0))

    assert m.weight is old


def test_early_assignment() -> None:
    class Broken(Model):
        def __init__(self) -> None:
            self.weight = nn.Parameter(1.0)

    with pytest.raises(RuntimeError, match="super"):
        Broken()
