from pathlib import Path

import numpy as np
import tensorforge as tf
from tensorforge import nn


def test_shared_features(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)

    shared = nn.Linear(
        3,
        6,
        dtype=np.float64,
        generator=rng,
    )

    classes = nn.Linear(
        6,
        3,
        dtype=np.float64,
        generator=rng,
    )

    boxes = nn.Linear(
        6,
        4,
        dtype=np.float64,
        generator=rng,
    )

    model = nn.ModuleDict(
        {
            "shared": shared,
            "classes": classes,
            "boxes": boxes,
        }
    )

    x = tf.Tensor(rng.normal(size=(8, 3)))

    labels = tf.Tensor([0, 1, 2, 0, 1, 2, 0, 1])

    targets = tf.Tensor(rng.normal(size=(8, 4)))

    def objectives() -> tuple[tf.Tensor, tf.Tensor]:
        h = shared(x).tanh()

        return (
            nn.CrossEntropyLoss()(classes(h), labels),
            nn.SmoothL1Loss()(boxes(h), targets),
        )

    def gradients(loss: tf.Tensor) -> np.ndarray:
        model.zero_grad()

        loss.backward(retain_graph=False)

        parts = []

        for p in shared.parameters():
            assert p.grad is not None

            parts.append(p.grad.numpy().ravel())

        return np.concatenate(parts)

    a = gradients(objectives()[0])
    b = gradients(objectives()[1])

    cls, box = objectives()

    combined = gradients(cls + 2.5 * box)

    assert np.any(a) and np.any(b)

    np.testing.assert_allclose(
        combined,
        a + 2.5 * b,
        rtol=1e-11,
        atol=1e-12,
    )

    assert all(p.grad is not None for p in model.parameters())

    path = tmp_path / "model.safetensors"

    tf.save(model.state_dict(), path)

    other = nn.ModuleDict(
        {
            "shared": nn.Linear(
                3,
                6,
                dtype=np.float64,
                generator=rng,
            ),
            "classes": nn.Linear(
                6,
                3,
                dtype=np.float64,
                generator=rng,
            ),
            "boxes": nn.Linear(
                6,
                4,
                dtype=np.float64,
                generator=rng,
            ),
        }
    )

    other.load_state_dict(tf.load(path))

    with tf.no_grad():
        h = other["shared"](x).tanh()

        assert (
            nn.CrossEntropyLoss()(
                other["classes"](h),
                labels,
            ).item()
            == cls.item()
        )

        assert (
            nn.SmoothL1Loss()(
                other["boxes"](h),
                targets,
            ).item()
            == box.item()
        )
