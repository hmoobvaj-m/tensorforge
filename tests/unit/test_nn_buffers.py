from typing import Any, cast

import pytest
from tensorforge import Tensor, nn


class Block(nn.Module):
    count: Tensor

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_slot_lifecycle() -> None:
    m = Block()

    m.register_buffer("mask", None, persistent=False)
    m.register_buffer("count", Tensor(0))

    assert list(dict(m.named_buffers())) == ["count"]

    mask = Tensor([True, False])

    m.mask = mask

    assert list(m.buffers()) == [mask, m.count]

    m.mask = None

    assert m._buffer_persistent["mask"] is False

    m.register_buffer("mask", mask)

    assert m._buffer_persistent["mask"] is True

    del m.mask

    assert "mask" not in m._buffer_persistent

    m.mask = mask

    assert list(m.buffers()) == [m.count]

    del m.mask

    m.register_buffer("mask", mask)

    assert list(m.buffers()) == [m.count, mask]


def test_nested_aliases() -> None:
    root, child = Block(), Block()

    shared, other = Tensor(1), Tensor(1)

    root.register_buffer("local", shared)

    root.left = root.right = child

    child.register_buffer("cache", shared, persistent=False)
    child.register_buffer("other", other)

    assert list(root.buffers(recurse=False)) == [shared]

    assert list(root.buffers()) == [shared, other]

    assert list(dict(root.named_buffers())) == [
        "local",
        "left.other",
    ]

    assert [k for k, _ in root.named_buffers(remove_duplicate=False)] == [
        "local",
        "left.cache",
        "left.other",
        "right.cache",
        "right.other",
    ]


@pytest.mark.parametrize(
    "bad",
    [1, Block(), nn.Parameter(1.0, requires_grad=False)],
)
def test_bad_replacement(bad: Any) -> None:
    m = Block()

    original = Tensor(1)

    m.register_buffer("count", original, persistent=False)

    with pytest.raises(TypeError):
        m.count = bad

    assert m.count is original
    assert m._buffer_persistent["count"] is False


def test_invalid_persistence() -> None:
    m = Block()

    with pytest.raises(TypeError, match="bool"):
        m.register_buffer("cache", None, persistent=cast(Any, 1))

    assert not hasattr(m, "cache")


def test_collisions() -> None:
    m = Block()

    m.weight = nn.Parameter(1.0)
    m.layer = Block()
    m.plain = Tensor(1)

    for name in ("weight", "layer", "plain", "train"):
        with pytest.raises(AttributeError):
            m.register_buffer(name, None)

    m.register_buffer("mask", None)

    with pytest.raises(AttributeError):
        m.add_module("mask", None)

    with pytest.raises(AttributeError):
        m.register_parameter("mask", None)

    assert list(m.buffers()) == []


def test_gradient_ownership() -> None:
    m = Block()

    weight = nn.Parameter(2.0)
    scale = Tensor(3.0, requires_grad=True)

    m.weight = weight

    m.register_buffer("scale", scale)

    assert list(m.parameters()) == [weight]

    (weight * scale).backward()

    assert weight.grad is not None and weight.grad.item() == 3

    m.zero_grad()

    assert weight.grad is None

    assert scale.grad is not None and scale.grad.item() == 2
