"""Train XOR with five optimizers and verify a mid-run restart."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorforge as tf
from tensorforge import nn, optim


def network(seed: int) -> nn.Sequential:
    rng = np.random.default_rng(seed)

    return nn.Sequential(
        nn.Linear(
            2,
            16,
            dtype=np.float64,
            generator=rng,
        ),
        nn.Tanh(),
        nn.Linear(
            16,
            1,
            dtype=np.float64,
            generator=rng,
        ),
    )


def run(kind: str, path: Path) -> None:
    x = tf.Tensor(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )

    y = tf.Tensor([[0.0], [1.0], [1.0], [0.0]])

    criterion = nn.BCEWithLogitsLoss()

    def optimizer(
        model: nn.Module,
    ) -> optim.SGD | optim.Adam | optim.AdamW:
        if kind == "adam":
            return optim.Adam(
                model.parameters(),
                lr=0.03,
            )

        if kind == "adamw":
            return optim.AdamW(
                model.parameters(),
                lr=0.03,
            )

        return optim.SGD(
            model.parameters(),
            lr=0.4 if kind == "sgd" else 0.1,
            momentum=0 if kind == "sgd" else 0.8,
            nesterov=kind == "nesterov",
        )

    model = network(42)

    opt = optimizer(model)

    def train(
        m: nn.Module,
        o: optim.Optimizer,
    ) -> None:
        o.zero_grad()

        criterion(
            m(x),
            y,
        ).backward(retain_graph=False)

        nn.utils.clip_grad_norm_(
            m.parameters(),
            1.0,
        )

        o.step()

    for _ in range(50):
        train(model, opt)

    tf.save_training_checkpoint(
        model,
        opt,
        path,
        epoch=50,
        step=50,
    )

    restored = network(99)

    other = optimizer(restored)

    progress = tf.load_training_checkpoint(
        restored,
        other,
        path,
    )

    for _ in range(progress.step, 200):
        train(model, opt)
        train(restored, other)

    for p, q in zip(
        model.parameters(),
        restored.parameters(),
        strict=True,
    ):
        np.testing.assert_array_equal(
            p.numpy(),
            q.numpy(),
            strict=True,
        )

    restored.eval()

    with tf.no_grad():
        logits = restored(x)

        loss = criterion(logits, y).item()

        accuracy = np.mean((logits.numpy() > 0) == y.numpy())

    print(f"{kind:10} loss={loss:.6f} accuracy={accuracy:.0%} restart=exact")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        for name in (
            "sgd",
            "momentum",
            "nesterov",
            "adam",
            "adamw",
        ):
            run(
                name,
                Path(directory) / "xor.safetensors",
            )
