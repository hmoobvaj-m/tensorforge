from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import tensorforge as tf
from safetensors.numpy import save as encode


@pytest.mark.parametrize(
    "dtype",
    [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "longlong",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "ulonglong",
        "float16",
        "float32",
        "float64",
    ],
)
def test_round_trip(tmp_path: Path, dtype: str) -> None:
    p = tmp_path / "model.safetensors"

    state = {
        k: tf.Tensor(np.array(v, dtype=dtype))
        for k, v in [
            ("scalar", 1),
            ("empty", np.empty((2, 0))),
            ("layer.mask", [[0, 1]]),
        ]
    }

    tf.save(state, p)

    loaded = tf.load(p, max_bytes=p.stat().st_size)

    assert loaded.keys() == state.keys()

    for k, v in state.items():
        np.testing.assert_array_equal(
            loaded[k].numpy(),
            v.numpy(),
            strict=True,
        )


def test_empty_and_endian(tmp_path: Path) -> None:
    p = tmp_path / "state"

    tf.save({}, p)

    assert tf.load(p) == {}

    tf.save(
        {
            "x": tf.Tensor(
                np.array([1.5], dtype=">f4"),
                requires_grad=True,
            )
        },
        p,
    )

    x = tf.load(p)["x"]

    assert x.item() == 1.5
    assert x.dtype == np.dtype("<f4")
    assert x.is_leaf and not x.requires_grad


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"x": 1},
        {"": tf.Tensor(1)},
        {"__metadata__": tf.Tensor(1)},
    ],
)
def test_invalid_save(tmp_path: Path, bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        tf.save(bad, tmp_path / "state")


def test_atomic_failure(tmp_path: Path) -> None:
    p = tmp_path / "state"

    tf.save({"x": tf.Tensor(2)}, p)

    with (
        patch(
            "tensorforge._checkpoint.os.replace",
            side_effect=OSError,
        ),
        pytest.raises(OSError),
    ):
        tf.save({}, p)

    assert list(tmp_path.iterdir()) == [p]

    assert tf.load(p)["x"].item() == 2


def test_limits_and_damage(tmp_path: Path) -> None:
    p = tmp_path / "state"

    tf.save({"x": tf.Tensor(2)}, p)

    for limit in (0, 1, True):
        with pytest.raises(ValueError, match="max_bytes"):
            tf.load(p, max_bytes=limit)

    data = bytearray(p.read_bytes())

    data[-1] ^= 1

    p.write_bytes(data)

    with pytest.raises(ValueError, match="checksum"):
        tf.load(p)

    p.write_bytes(data[:-1])

    with pytest.raises(ValueError, match="SafeTensors"):
        tf.load(p)

    p.write_bytes(b"bad")

    with pytest.raises(ValueError, match="length"):
        tf.load(p)


@pytest.mark.parametrize(
    "header",
    [
        b"[]",
        b'{"x":1,"x":2}',
        b"[" * 3000 + b"]" * 3000,
    ],
)
def test_invalid_headers(tmp_path: Path, header: bytes) -> None:
    p = tmp_path / "state"

    p.write_bytes(len(header).to_bytes(8, "little") + header)

    with pytest.raises(ValueError):
        tf.load(p)


def test_policy(tmp_path: Path) -> None:
    p = tmp_path / "state"

    p.write_bytes(
        encode(
            {},
            metadata={"tensorforge.version": "2"},
        )
    )

    with pytest.raises(ValueError, match="version"):
        tf.load(p)

    tf.save({"a": tf.Tensor(1)}, p)

    with (
        patch("tensorforge._checkpoint._MAX_KEYS", 0),
        pytest.raises(ValueError, match="Too many"),
    ):
        tf.load(p)

    with patch("tensorforge._checkpoint.os.fstat") as stat:
        stat.return_value.st_size = 4

        with pytest.raises(ValueError, match="changed"):
            tf.load(p)

    with (
        patch(
            "tensorforge._checkpoint.json.loads",
            side_effect=RecursionError,
        ),
        pytest.raises(ValueError, match="nesting"),
    ):
        tf.load(p)


def test_model_restore(tmp_path: Path) -> None:
    class Model(tf.nn.Module):
        def __init__(self) -> None:
            super().__init__()

            self.weight = tf.nn.Parameter(2.0)

            self.register_buffer(
                "cache",
                tf.Tensor(0),
                persistent=False,
            )

        def forward(self, x: tf.Tensor) -> tf.Tensor:
            return x * self.weight

    m = Model()

    p = tmp_path / "model.safetensors"

    tf.save(m.state_dict(), p)

    m.load_state_dict({"weight": tf.Tensor(7.0)})

    state = tf.load(p)

    assert list(state) == ["weight"]

    m.load_state_dict(state)

    y = m(tf.Tensor(3.0))

    assert y.item() == 6

    y.backward()

    assert m.weight.grad is not None
    assert m.weight.grad.item() == 3
