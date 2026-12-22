from inspect import isabstract
from typing import Any, cast

import pytest
import tensorforge as tf
from tensorforge import nn


class Scale(nn.Module):
    def forward(
        self,
        x: tf.Tensor,
        *,
        factor: float = 2.0,
    ) -> tf.Tensor:
        return x * factor if self.training else x


class Broken(Scale):
    def __init__(self) -> None:
        pass


def test_abstract_contract() -> None:
    assert isabstract(nn.Module)
    assert not isabstract(Scale)


def test_modes_and_dispatch() -> None:
    a = Scale()
    b = Scale()

    x = tf.Tensor(3.0)

    assert a.training
    assert a(x, factor=4.0).item() == 12

    assert a.eval() is a
    assert not a.training

    assert a(x) is x
    assert b.training

    assert a.train(False) is a
    assert not a.training

    assert a.train() is a
    assert a(x).item() == 6


@pytest.mark.parametrize("mode", [0, 1, None, "false"])
def test_invalid_mode(mode: object) -> None:
    model = Scale().eval()

    with pytest.raises(TypeError, match="bool"):
        model.train(cast(Any, mode))

    assert not model.training


def test_missing_initialization() -> None:
    model = Broken()

    with pytest.raises(RuntimeError, match="super"):
        model(tf.Tensor(1.0))

    with pytest.raises(RuntimeError, match="super"):
        model.eval()

    with pytest.raises(RuntimeError, match="super"):
        _ = model.training


def test_forward_errors_propagate() -> None:
    class Failing(nn.Module):
        def forward(self) -> tf.Tensor:
            raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        Failing()()


def test_eval_image_gradient() -> None:
    class ChannelScore(nn.Module):
        def forward(
            self,
            image: tf.Tensor,
            weights: tf.Tensor,
        ) -> tf.Tensor:
            return (image * weights).sum()

    model = ChannelScore().eval()

    image = tf.Tensor(
        [[[1.0, 2.0, 3.0]]],
        requires_grad=True,
    )

    weights = tf.Tensor([0.25, 0.5, 0.25])

    score = model(image, weights)

    score.backward(retain_graph=False)

    assert image.grad is not None

    assert image.grad.numpy().tolist() == [[[0.25, 0.5, 0.25]]]

    with tf.no_grad():
        assert not model(image, weights).requires_grad

    assert not model.training
