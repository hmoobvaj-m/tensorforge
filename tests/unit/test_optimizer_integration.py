"""End-to-end CPU training and resume contracts."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn, optim

KINDS = ("sgd", "momentum", "nesterov", "adam", "adamw")


def make(
    kind: str,
    model: nn.Module,
    lr: float = 0.05,
) -> Any:
    if kind in ("adam", "adamw"):
        cls = optim.Adam if kind == "adam" else optim.AdamW

        return cls(model.parameters(), lr=lr)

    return optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0 if kind == "sgd" else 0.8,
        nesterov=kind == "nesterov",
    )


def linear(outputs: int, seed: int = 42) -> nn.Linear:
    return nn.Linear(
        2,
        outputs,
        dtype=np.float64,
        generator=np.random.default_rng(seed),
    )


def equal(
    a: nn.Module,
    b: nn.Module,
    *,
    exact: bool = True,
) -> None:
    left = a.state_dict()
    right = b.state_dict()

    assert left.keys() == right.keys()

    for name in left:
        x = left[name].numpy()
        y = right[name].numpy()

        if exact:
            np.testing.assert_array_equal(
                x,
                y,
                strict=True,
            )
        else:
            np.testing.assert_allclose(
                x,
                y,
                rtol=1e-11,
                atol=1e-12,
            )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "task",
    ["regression", "xor", "classes"],
)
def test_learn(kind: str, task: str) -> None:
    model: nn.Module
    criterion: nn.Module

    if task == "classes":
        x = tf.Tensor(
            [
                [2.0, 0.0],
                [2.0, 1.0],
                [-2.0, 1.0],
                [-2.0, 0.0],
                [0.0, -2.0],
                [1.0, -2.0],
            ]
        )

        y = tf.Tensor([0, 0, 1, 1, 2, 2])

        model = linear(3)
        criterion = nn.CrossEntropyLoss()

    else:
        x = tf.Tensor(
            [
                [-1.0, -1.0],
                [-1.0, 1.0],
                [1.0, -1.0],
                [1.0, 1.0],
            ]
        )

        if task == "xor":
            y = tf.Tensor([[0.0], [1.0], [1.0], [0.0]])

            model = nn.Sequential(
                linear(8),
                nn.Tanh(),
                nn.Linear(
                    8,
                    1,
                    dtype=np.float64,
                    generator=np.random.default_rng(7),
                ),
            )

            criterion = nn.BCEWithLogitsLoss()

        else:
            y = x @ tf.Tensor([[2.0], [-1.0]]) + 0.5

            model = linear(1)
            criterion = nn.MSELoss()

    opt = make(
        kind,
        model,
        0.4 if task == "xor" and kind == "sgd" else 0.05,
    )

    initial = criterion(model(x), y).item()

    for _ in range(300 if task == "xor" else 150):
        opt.zero_grad()

        criterion(model(x), y).backward(retain_graph=False)

        norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            2.0,
        )

        assert np.isfinite(norm)

        opt.step()

    model.eval()

    out = model(x)

    assert criterion(out, y).item() < 0.25 * initial

    if task == "regression":
        np.testing.assert_allclose(
            out.numpy(),
            y.numpy(),
            atol=0.01,
        )

    elif task == "xor":
        np.testing.assert_array_equal(
            out.numpy() > 0,
            y.numpy(),
        )

    else:
        np.testing.assert_array_equal(
            out.numpy().argmax(axis=1),
            y.numpy(),
        )


@pytest.mark.parametrize("kind", KINDS)
def test_microbatches(kind: str) -> None:
    a = linear(1)
    b = linear(1)

    full = make(kind, a)
    split = make(kind, b)

    x = np.array(
        [
            [1.0, 2.0],
            [-1.0, 3.0],
            [4.0, 1.0],
            [0.0, -1.0],
        ]
    )

    y = np.array([[2.0], [3.0], [-4.0], [1.0]])

    loss = nn.MSELoss()

    for _ in range(5):
        full.zero_grad()
        split.zero_grad()

        loss(
            a(tf.Tensor(x)),
            tf.Tensor(y),
        ).backward(retain_graph=False)

        for batch in (slice(0, 1), slice(1, 4)):
            part = loss(
                b(tf.Tensor(x[batch])),
                tf.Tensor(y[batch]),
            )

            (part * (len(y[batch]) / len(y))).backward(retain_graph=False)

        for p, q in zip(
            a.parameters(),
            b.parameters(),
            strict=True,
        ):
            assert p.grad is not None
            assert q.grad is not None

            np.testing.assert_allclose(
                p.grad.numpy(),
                q.grad.numpy(),
                rtol=1e-11,
                atol=1e-12,
            )

        for opt in (full, split):
            assert (
                nn.utils.clip_grad_norm_(
                    opt.params,
                    0.25,
                )
                > 0.25
            )

            opt.step()

        equal(a, b, exact=False)


@pytest.mark.parametrize("kind", KINDS)
def test_shared_and_skipped(kind: str) -> None:
    layer = linear(1)

    model = nn.ModuleDict(
        {
            "left": layer,
            "right": layer,
        }
    )

    frozen = nn.Parameter(
        2.0,
        requires_grad=False,
    )

    unused = nn.Parameter(3.0)

    model.register_parameter("frozen", frozen)
    model.register_parameter("unused", unused)

    opt = make(kind, model)

    assert len(opt.params) == 4

    x = tf.Tensor([[2.0, -3.0]])

    (model["left"](x) + model["right"](x)).sum().backward()

    assert layer.weight.grad is not None

    np.testing.assert_array_equal(
        layer.weight.grad.numpy(),
        [[4.0, -6.0]],
    )

    nn.utils.clip_grad_value_(
        model.parameters(),
        1,
    )

    assert layer.weight.grad is not None

    np.testing.assert_array_equal(
        layer.weight.grad.numpy(),
        [[1.0, -1.0]],
    )

    opt.step()

    assert frozen.item() == 2
    assert unused.item() == 3

    for p, slot in zip(
        opt.params,
        opt.state_dict()["slots"],
        strict=True,
    ):
        if p is frozen or p is unused:
            assert p.grad is None
            assert slot is None


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_recovery(
    kind: str,
    tmp_path: Path,
) -> None:
    a = linear(1)
    b = linear(1, 99)

    left = make(kind, a)
    right = make(kind, b, lr=0.9)

    path = tmp_path / "training.safetensors"

    def step(
        model: nn.Module,
        opt: Any,
        i: int,
    ) -> None:
        opt.zero_grad()

        out = model(tf.Tensor([[1.0, float(i % 3)]]))

        ((out - 3) ** 2).sum().backward(retain_graph=False)

        nn.utils.clip_grad_norm_(
            model.parameters(),
            0.4,
        )

        opt.step()

    for i in range(4):
        step(a, left, i)

    tf.save_training_checkpoint(
        a,
        left,
        path,
        epoch=1,
        step=4,
    )

    progress = tf.load_training_checkpoint(
        b,
        right,
        path,
    )

    assert progress == tf.TrainingProgress(1, 4)
    assert right.lr == left.lr

    equal(a, b)

    step(a, left, 4)
    step(b, right, 4)

    damaged = bytearray(path.read_bytes())

    damaged[-1] ^= 1

    path.write_bytes(damaged)

    with pytest.raises(
        ValueError,
        match="checksum",
    ):
        tf.load_training_checkpoint(
            b,
            right,
            path,
        )

    equal(a, b)

    for i in range(5, 12):
        step(a, left, i)
        step(b, right, i)

        equal(a, b)
