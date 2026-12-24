from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import Tensor, nn


def test_order() -> None:
    a, b = nn.ReLU(), nn.Tanh()

    heads = nn.ModuleDict()

    keys = heads.keys()

    heads["first"] = a

    heads.update(
        {
            "second": b,
            "alias": a,
        }
    )

    heads.update(heads)

    assert len(heads) == 3
    assert "first" in heads

    assert list(keys) == [
        "first",
        "second",
        "alias",
    ]

    assert list(heads.values()) == [
        a,
        b,
        a,
    ]

    assert list(heads.items()) == [
        ("first", a),
        ("second", b),
        ("alias", a),
    ]

    heads["first"] = b

    assert list(heads) == [
        "first",
        "second",
        "alias",
    ]

    del heads["second"]

    assert list(heads) == [
        "first",
        "alias",
    ]

    assert heads["first"] is b
    assert heads["alias"] is a

    assert list(nn.ModuleDict(heads).items()) == list(heads.items())


def test_missing_and_reserved() -> None:
    heads = nn.ModuleDict()

    for key in ("missing", "training", "_module_names"):
        with pytest.raises(KeyError):
            heads[key]

        with pytest.raises(KeyError):
            del heads[key]

    with pytest.raises(NotImplementedError):
        heads(Tensor(1.0))

    assert heads.training


@pytest.mark.parametrize(
    "key,error",
    [
        (1, TypeError),
        ("", ValueError),
        ("a.b", ValueError),
        ("_hidden", ValueError),
        ("class", ValueError),
        ("keys", AttributeError),
    ],
)
def test_invalid_name(
    key: Any,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        nn.ModuleDict({key: nn.Tanh()})


@pytest.mark.parametrize(
    "bad",
    [None, 1, Tensor(1.0)],
)
def test_rollback(bad: Any) -> None:
    old = nn.Linear(2, 1)

    heads = nn.ModuleDict(
        {
            "a": old,
            "b": old,
        }
    )

    with pytest.raises(TypeError):
        heads.update(
            {
                "a": nn.ReLU(),
                "extra": nn.Tanh(),
                "b": bad,
            }
        )

    assert list(heads.items()) == [
        ("a", old),
        ("b", old),
    ]

    assert list(heads.parameters()) == list(old.parameters())

    assert not hasattr(heads, "extra")


def test_cycle_and_input() -> None:
    heads = nn.ModuleDict()

    parent = nn.Sequential(heads)

    with pytest.raises(ValueError):
        heads.update(
            {
                "valid": nn.ReLU(),
                "loop": parent,
            }
        )

    assert len(heads) == 0

    bad: Any = [("key", nn.ReLU())]

    with pytest.raises(TypeError):
        heads.update(bad)


def test_checkpoint(tmp_path: Path) -> None:
    def build() -> nn.ModuleDict:
        layer = nn.Linear(2, 1, dtype=np.float64)

        return nn.ModuleDict(
            {
                "first": layer,
                "second": layer,
            }
        )

    heads = build()

    assert len(list(heads.parameters())) == 2

    assert list(heads.state_dict()) == [
        "first.weight",
        "first.bias",
        "second.weight",
        "second.bias",
    ]

    path = tmp_path / "heads.safetensors"

    tf.save(heads.state_dict(), path)

    other = build().eval()

    other.load_state_dict(tf.load(path))

    assert not other["first"].training

    assert other["first"] is other["second"]

    x = Tensor([[1.0, 2.0]])

    np.testing.assert_array_equal(
        heads["first"](x).numpy(),
        other["second"](x).numpy(),
    )

    del other["first"]

    assert list(other.state_dict()) == [
        "second.weight",
        "second.bias",
    ]
