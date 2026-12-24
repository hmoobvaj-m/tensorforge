import numpy as np
import pytest
import tensorforge as tf
import torch
from tensorforge.nn.functional import Reduction


@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (3, 4),
        (2, 4, 3),
        (2, 4, 3, 5),
    ],
)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("raw_logits", [False, True])
def test_class_index_loss(
    raw_logits: bool,
    shape: tuple[int, ...],
    reduction: Reduction,
    dtype: type[np.float32] | type[np.float64],
) -> None:
    rng = np.random.default_rng(42)

    axis = 0 if len(shape) == 1 else 1

    labels = rng.integers(
        0,
        4,
        size=shape[:axis] + shape[axis + 1 :],
        dtype=np.int64,
    )

    if labels.size > 1:
        labels.flat[1] = -100

    data = rng.normal(size=shape).astype(dtype)

    x = tf.Tensor(data, requires_grad=True)
    u = torch.tensor(data, requires_grad=True)

    if raw_logits:
        a = tf.nn.CrossEntropyLoss(reduction)(
            x,
            tf.Tensor(labels),
        )

        b = torch.nn.CrossEntropyLoss(reduction=reduction)(
            u,
            torch.tensor(labels),
        )

    else:
        a = tf.nn.NLLLoss(reduction)(
            x.log_softmax(axis),
            tf.Tensor(labels),
        )

        b = torch.nn.NLLLoss(reduction=reduction)(
            u.log_softmax(axis),
            torch.tensor(labels),
        )

    seed = np.arange(
        1,
        a.size + 1,
        dtype=dtype,
    ).reshape(a.shape)

    a.backward(tf.Tensor(seed))
    b.backward(torch.tensor(seed))

    assert x.grad is not None and u.grad is not None

    np.testing.assert_allclose(
        a.numpy(),
        b.detach().numpy(),
        rtol=2e-6,
        atol=1e-6,
        strict=True,
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        u.grad.numpy(),
        rtol=2e-6,
        atol=2e-6,
        strict=True,
    )
