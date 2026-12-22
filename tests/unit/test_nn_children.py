from collections.abc import Iterator
from typing import Any, cast

import pytest
from tensorforge import Tensor, nn


class Block(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Scale(nn.Module):
    def __init__(self, weight: nn.Parameter) -> None:
        super().__init__()

        self.weight = weight

    def forward(self, x: Tensor) -> Tensor:
        return x * self.weight


def test_shared_gradient() -> None:
    p = nn.Parameter(2.0)

    a = Scale(p)
    b = Scale(p)

    root = Block()

    root.left = a
    root.right = b
    root.alias = a

    assert list(root.children()) == [a, b]
    assert list(root.modules()) == [root, a, b]

    assert list(root.parameters(recurse=False)) == []

    assert list(root.named_parameters()) == [
        ("left.weight", p),
    ]

    assert list(dict(root.named_parameters(remove_duplicate=False))) == [
        "left.weight",
        "right.weight",
        "alias.weight",
    ]

    x = Tensor(3.0, requires_grad=True)

    (a(x) + b(x)).backward()

    assert p.grad is not None
    assert p.grad.item() == 6

    root.zero_grad()

    assert p.grad is None
    assert x.grad is not None


def test_slots() -> None:
    root = Block()
    a = Block()
    b = Block()

    root.add_module("first", None)

    root.second = b

    assert list(root.children()) == [b]

    root.first = a

    assert list(root.children()) == [a, b]

    root.first = None

    assert list(root.children()) == [b]

    del root.first

    root.first = a

    assert list(root.children()) == [b, a]

    root.first = b

    assert list(root.children()) == [b]


def test_cycles_are_atomic() -> None:
    a = Block()
    b = Block()
    c = Block()
    old = Block()

    a.next = b
    b.next = c
    c.next = old

    for node in (a, b, c):
        with pytest.raises(ValueError, match="cycle"):
            c.next = node

        assert list(c.children()) == [old]

    assert list(a.modules()) == [a, b, c, old]


def test_invalid_children() -> None:
    root = Block()

    root.add_module("child", None)
    root.register_parameter("weight", None)

    with pytest.raises(TypeError):
        root.add_module("child", cast(Any, 1))

    with pytest.raises(AttributeError):
        root.register_parameter("child", None)

    with pytest.raises(AttributeError):
        root.add_module("weight", None)

    with pytest.raises(RuntimeError, match="super"):
        root.add_module("child", object.__new__(Block))


def test_cycle_check_uses_registered_links() -> None:
    class Hidden(Block):
        def modules(self) -> Iterator[nn.Module]:
            return iter(())

    root = Block()
    child = Hidden()
    shared = Block()

    child.first = child.second = shared

    child.add_module("empty", None)

    root.child = child

    with pytest.raises(ValueError, match="cycle"):
        shared.add_module("back", root)


def test_deep_chain() -> None:
    root = node = Block()

    for _ in range(1100):
        child = Block()

        node.add_module("child", child)

        node = child

    assert sum(1 for _ in root.modules()) == 1101
