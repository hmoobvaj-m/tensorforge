from inspect import isabstract
from typing import Any

import pytest
import tensorforge as tf
from tensorforge import nn, optim


class Probe(optim.Optimizer):
    def step(self) -> None:
        self.observed = [(p, g.item()) for p, g in self._iter_gradients()]


def test_abstract_api() -> None:
    assert isabstract(tf.optim.Optimizer)
    assert not isabstract(Probe)


def test_snapshot_and_identity() -> None:
    a, b = nn.Parameter(1.0), nn.Parameter(1.0)

    source = [b, a]
    opt = Probe(iter(source))

    source.clear()

    assert len(opt.params) == 2
    assert opt.params[0] is b
    assert opt.params[1] is a

    with pytest.raises(AttributeError):
        object.__setattr__(opt, "params", ())


@pytest.mark.parametrize(
    "bad",
    [
        None,
        1,
        nn.Parameter(1.0),
        {nn.Parameter(1.0)},
        [tf.Tensor(1.0)],
    ],
)
def test_invalid_inputs(bad: Any) -> None:
    with pytest.raises(TypeError):
        Probe(bad)


def test_empty_and_duplicate() -> None:
    p = nn.Parameter(1.0)

    (p * 3).backward()

    with pytest.raises(ValueError, match="at least one"):
        Probe(iter(()))

    with pytest.raises(ValueError, match="Duplicate"):
        Probe([p, p])

    assert p.grad is not None and p.grad.item() == 3


def test_shared_module() -> None:
    layer = nn.Linear(2, 2)

    model = nn.Sequential(layer, layer)

    opt = Probe(model.parameters())

    assert len(opt.params) == 2
    assert opt.params[0] is layer.weight
    assert opt.params[1] is layer.bias


def test_gradient_lifecycle() -> None:
    x = nn.Parameter(2.0)
    unused = nn.Parameter(3.0)
    outside = nn.Parameter(4.0)

    frozen = nn.Parameter(5.0, requires_grad=False)

    opt = Probe([frozen, x, unused])

    assert opt.params[0] is frozen

    loss = x * frozen + outside

    loss.backward()
    loss.backward()

    opt.step()

    assert opt.observed == [(x, 10.0)]

    opt.zero_grad()
    opt.zero_grad()

    opt.step()

    assert opt.observed == []
    assert x.grad is None and x.item() == 2
    assert outside.grad is not None and outside.grad.item() == 2

    (x * 0).backward()

    opt.step()

    assert opt.observed == [(x, 0.0)]
