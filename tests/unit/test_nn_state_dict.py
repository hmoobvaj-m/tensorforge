from typing import Any, cast

import pytest
from tensorforge import Tensor, nn


class Block(nn.Module):
    a: nn.Parameter
    b: nn.Parameter
    weight: nn.Parameter

    def forward(self, x: Tensor) -> Tensor:
        return x


def test_snapshot() -> None:
    m, child = Block(), Block()

    m.left = m.right = child

    m.register_parameter("bias", None)
    m.register_buffer("empty", None)

    child.weight = nn.Parameter(2.0)

    child.register_buffer("count", Tensor(4))
    child.register_buffer("cache", Tensor(5), persistent=False)

    state = m.state_dict()

    assert list(state) == [
        "left.weight",
        "left.count",
        "right.weight",
        "right.count",
    ]

    assert state["left.weight"] is not state["right.weight"]

    assert all(v.is_leaf and not v.requires_grad for v in state.values())

    m.load_state_dict(state)

    m.load_state_dict(
        {"right.weight": Tensor(8.0)},
        strict=False,
    )

    assert child.weight.item() == 8
    assert state["left.weight"].item() == 2


def test_swap_and_identity() -> None:
    m = Block().eval()

    a = nn.Parameter(2.0)
    b = nn.Parameter(5.0, requires_grad=False)

    m.a, m.b = a, b

    (a * b).backward()

    assert a.grad is not None

    assert m.load_state_dict({"a": b, "b": a}) == nn.LoadResult((), ())

    assert m.a is a and m.b is b

    assert a.item() == 5 and b.item() == 2

    assert a.grad is None
    assert a.requires_grad and not b.requires_grad
    assert not m.training


def test_partial_load() -> None:
    m = Block()

    m.a, m.b = nn.Parameter(1.0), nn.Parameter(2.0)

    incoming = {
        "a": Tensor(9.0),
        "extra": Tensor(0),
    }

    with pytest.raises(ValueError, match="key mismatch"):
        m.load_state_dict(incoming)

    assert m.a.item() == 1

    result = m.load_state_dict(incoming, strict=False)

    assert result == nn.LoadResult(("b",), ("extra",))

    assert m.a.item() == 9 and m.b.item() == 2


@pytest.mark.parametrize("bad", [None, {1: Tensor(2)}])
def test_invalid_mapping(bad: Any) -> None:
    with pytest.raises(TypeError):
        Block().load_state_dict(bad)


def test_invalid_strict() -> None:
    with pytest.raises(TypeError):
        Block().load_state_dict({}, strict=cast(Any, 1))


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (1, TypeError),
        (Tensor(1), TypeError),
        (Tensor([1.0]), ValueError),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_validation_before_write(
    bad: Any,
    error: type[Exception],
    strict: bool,
) -> None:
    m = Block()

    m.a, m.b = nn.Parameter(2.0), nn.Parameter(3.0)

    loss = m.a * m.b

    with pytest.raises(error, match="b:"):
        m.load_state_dict(
            {"a": Tensor(9.0), "b": bad},
            strict=strict,
        )

    assert m.a.item() == 2 and m.b.item() == 3

    loss.backward()

    assert m.a.grad is not None
    assert m.a.grad.item() == 3


def test_alias_conflict() -> None:
    m = Block()

    shared = nn.Parameter(1.0)

    m.a = m.b = shared

    with pytest.raises(ValueError, match="Conflicting"):
        m.load_state_dict(
            {
                "a": Tensor(2.0),
                "b": Tensor(3.0),
            }
        )

    assert shared.item() == 1


def test_nonleaf_buffer() -> None:
    m = Block()

    m.register_buffer("derived", nn.Parameter(1.0) * 2)

    with pytest.raises(ValueError, match="leaf"):
        m.load_state_dict(m.state_dict())


def test_stale_backward() -> None:
    m = Block()

    w = nn.Parameter(2.0)

    m.weight = w

    x = Tensor(3.0, requires_grad=True)

    old = x * w

    m.load_state_dict({"weight": Tensor(5.0)})

    with pytest.raises(RuntimeError, match="Recompute"):
        old.backward()

    assert x.grad is None and w.grad is None

    (x * w).backward()

    assert x.grad is not None
    assert x.grad.item() == 5


def test_constant_buffer_keeps_forward_value() -> None:
    m = Block()

    scale = Tensor(2.0)

    m.register_buffer("scale", scale)

    x = Tensor(3.0, requires_grad=True)

    old = x * scale

    m.load_state_dict({"scale": Tensor(5.0)})

    old.backward()

    assert x.grad is not None
    assert x.grad.item() == 2
    assert scale.item() == 5
