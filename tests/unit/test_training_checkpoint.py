import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from safetensors.numpy import save_file
from tensorforge import _training, nn, optim


def network() -> nn.Linear:
    model = nn.Linear(
        2,
        1,
        dtype=np.float64,
    )

    model.register_buffer(
        "offset",
        tf.Tensor(5.0),
    )

    return model


@pytest.mark.parametrize(
    "kind,kw",
    [
        (optim.SGD, {}),
        (optim.SGD, dict(momentum=0.7)),
        (optim.SGD, dict(momentum=0.8, nesterov=True)),
        (optim.Adam, {}),
        (optim.AdamW, {}),
    ],
)
def test_resume(
    tmp_path: Path,
    kind: Any,
    kw: dict[str, Any],
) -> None:
    a = network()
    b = network()

    opt = kind(
        a.parameters(),
        lr=0.03,
        weight_decay=0.1,
        **kw,
    )

    other = kind(
        b.parameters(),
        lr=0.9,
    )

    a.weight.sum().backward()

    opt.step()

    path = tmp_path / "train.safetensors"

    tf.save_training_checkpoint(
        a,
        opt,
        path,
        epoch=2,
        step=17,
    )

    b.register_buffer("offset", tf.Tensor(0.0))

    b.weight.sum().backward()

    result = tf.load_training_checkpoint(
        b,
        other,
        path,
    )

    assert result == tf.TrainingProgress(2, 17)

    assert dict(b.named_buffers())["offset"].item() == 5
    assert b.weight.grad is None

    assert other.state_dict()["config"] == opt.state_dict()["config"]

    for _ in range(5):
        for model, run in ((a, opt), (b, other)):
            run.zero_grad()

            (model(tf.Tensor([[1.0, -2.0]])) ** 2).sum().backward()

            run.step()

        for p, q in zip(
            a.parameters(),
            b.parameters(),
            strict=True,
        ):
            np.testing.assert_array_equal(
                p.numpy(),
                q.numpy(),
                strict=True,
            )


@pytest.mark.parametrize(
    "case",
    [
        "format",
        "history",
        "betas",
        "count",
        "marker",
        "missing",
        "extra",
        "second",
        "shape",
        "checksum",
        "manifest",
        "nesting",
        "progress",
    ],
)
def test_reject(tmp_path: Path, case: str) -> None:
    a = network()
    b = network()

    kind: Any = optim.SGD if case == "marker" else optim.AdamW

    kw = {"momentum": 0.5} if case == "marker" else {}

    opt = kind(
        a.parameters(),
        lr=0.03,
        **kw,
    )

    target = kind(
        b.parameters(),
        lr=0.9,
        **kw,
    )

    a.weight.sum().backward()

    opt.step()

    graph = b.weight.sum()

    graph.backward()

    original = b.weight.numpy().copy()

    path = tmp_path / "bad.safetensors"

    tf.save_training_checkpoint(
        a,
        opt,
        path,
        epoch=1,
        step=2,
    )

    tensors = tf.load(path)

    data = json.loads(tensors["manifest"].numpy().tobytes())

    h = data["history"]

    match case:
        case "format":
            data["format"] = "v2"

        case "history":
            h["optimizer"] = "Adam"

        case "betas":
            h["config"]["betas"] = None

        case "count":
            h["slots"] = []

        case "marker":
            h["slots"][0] = "bad"

        case "missing":
            del tensors["model.weight"]

        case "extra":
            tensors["extra"] = tf.Tensor(1.0)

        case "second":
            tensors["optim.0.second"] = tf.Tensor([[-1.0, 0.0]])

        case "shape":
            tensors["model.weight"] = tf.Tensor(1.0)

        case "progress":
            data["epoch"] = True

    raw = b"[" * 10000 if case == "nesting" else json.dumps(data).encode()

    tensors["manifest"] = (
        tf.Tensor(1.0) if case == "manifest" else tf.Tensor(np.frombuffer(raw, dtype=np.uint8))
    )

    if case == "checksum":
        save_file(
            {k: t.numpy() for k, t in tensors.items()},
            str(path),
        )
    else:
        tf.save(tensors, path)

    with pytest.raises(ValueError):
        tf.load_training_checkpoint(
            b,
            target,
            path,
        )

    assert target.lr == 0.9

    assert target.state_dict()["slots"] == [None, None]

    np.testing.assert_array_equal(
        b.weight.numpy(),
        original,
    )

    graph.backward()

    assert b.weight.grad is not None

    np.testing.assert_array_equal(
        b.weight.grad.numpy(),
        [[2.0, 2.0]],
    )


def test_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = network()

    opt = optim.Adam(a.parameters())

    path = tmp_path / "train.safetensors"

    tf.save_training_checkpoint(
        a,
        opt,
        path,
        epoch=0,
        step=0,
    )

    original = path.read_bytes()

    with pytest.raises(ValueError):
        tf.load_training_checkpoint(
            a,
            opt,
            path,
            max_bytes=10,
        )

    invalid: Any = object()

    with pytest.raises(TypeError):
        tf.save_training_checkpoint(
            a,
            invalid,
            path,
            epoch=0,
            step=0,
        )

    monkeypatch.setattr(
        _training,
        "_LIMIT",
        1,
    )

    with pytest.raises(ValueError):
        tf.save_training_checkpoint(
            a,
            opt,
            path,
            epoch=0,
            step=0,
        )

    assert path.read_bytes() == original
