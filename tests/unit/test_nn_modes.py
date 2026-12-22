from collections.abc import Iterator
from typing import Any, cast

import pytest
import tensorforge as tf
from tensorforge import nn


class Block(nn.Module):
    def forward(self, x: tf.Tensor) -> tf.Tensor:
        return x * 2 if self.training else x * 3


def test_mixed_modes() -> None:
    root, encoder, layer, head = (Block() for _ in range(4))

    root.encoder = encoder
    encoder.layer = layer
    root.head = head

    encoder.eval()

    assert root.training and head.training
    assert not encoder.training and not layer.training

    assert root.train() is root
    assert all(m.training for m in root.modules())

    assert root.train(False) is root
    assert not any(m.training for m in root.modules())


def test_invalid_mode_preserves_mixed_state() -> None:
    root, child = Block(), Block().eval()

    root.child = child

    with pytest.raises(TypeError, match="bool"):
        root.train(cast(Any, 1))

    assert root.training and not child.training


def test_shared_child_updated_once() -> None:
    class Counted(Block):
        writes = 0

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_training":
                self.writes += 1

            super().__setattr__(name, value)

    root, left, right = Block(), Block(), Block()

    root.left, root.right = left, right

    shared = Counted()

    left.layer = right.layer = shared

    before = shared.writes

    root.eval()

    assert shared.writes == before + 1
    assert not shared.training

    left.train()

    assert shared.training and not right.training


def test_registration_changes() -> None:
    root, old, new = Block().eval(), Block(), Block()

    root.add_module("empty", None)

    root.layer = old

    assert old.training

    root.layer = new

    root.eval()

    assert old.training and not new.training

    del root.layer

    root.train()

    assert not new.training


def test_private_walk() -> None:
    class Hidden(Block):
        def modules(self) -> Iterator[nn.Module]:
            return iter(())

    root, child = Hidden(), Block()

    root.child = child

    root.eval()

    assert not root.training and not child.training


def test_deep_modes() -> None:
    root = node = Block()

    for _ in range(1100):
        child = Block()

        node.add_module("child", child)

        node = child

    root.eval()

    assert not node.training

    root.train()

    assert node.training


def test_mode_and_autograd_are_independent() -> None:
    root, layer = Block(), Block()

    root.layer = layer

    weight = nn.Parameter(2.0)
    frozen = nn.Parameter(1.0, requires_grad=False)

    layer.weight, layer.bias = weight, frozen

    root.eval()

    layer(weight).backward()

    root.train()

    assert weight.grad is not None and weight.grad.item() == 3
    assert weight.requires_grad and not frozen.requires_grad

    with tf.no_grad():
        result = layer(weight)

        assert result.item() == 4 and not result.requires_grad

    assert layer.training
