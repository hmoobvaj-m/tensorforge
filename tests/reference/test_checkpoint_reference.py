from pathlib import Path

import tensorforge as tf
import torch
from safetensors.torch import load_file, save_file


def test_interoperability(tmp_path: Path) -> None:
    p = tmp_path / "model.safetensors"

    tf.save(
        {"layer.weight": tf.Tensor([1.5, 2.5])},
        p,
    )

    weight = load_file(str(p))["layer.weight"]

    assert weight.dtype == torch.float64
    assert weight.tolist() == [1.5, 2.5]

    save_file(
        {"weight": weight + 1},
        str(p),
    )

    assert tf.load(p)["weight"].numpy().tolist() == [2.5, 3.5]
