import numpy as np
import pytest
import tensorforge as tf
from tensorforge import nn
from tensorforge.nn.loss import _Loss

LOSSES = (
    nn.MSELoss,
    nn.L1Loss,
    nn.SmoothL1Loss,
    nn.HuberLoss,
    nn.BCELoss,
    nn.BCEWithLogitsLoss,
    nn.NLLLoss,
    nn.CrossEntropyLoss,
)


@pytest.mark.parametrize("cls", LOSSES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_loss_contract(cls: type[_Loss], dtype: type[np.floating]) -> None:
    x = tf.Tensor(
        [[0.25, 0.75], [0.5, 0.5]],
        dtype=dtype,
        requires_grad=True,
    )

    categorical = cls in (nn.NLLLoss, nn.CrossEntropyLoss)

    y = tf.Tensor([0, 1]) if categorical else tf.Tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)

    data = x.log_softmax(1) if cls is nn.NLLLoss else x

    each = cls("none")(data, y)
    total = cls("sum")(data, y)

    criterion = cls()
    avg = criterion(data, y)

    assert each.shape == y.shape
    assert total.shape == avg.shape == ()

    assert each.dtype == total.dtype == avg.dtype == x.dtype

    expected = each.numpy().astype(np.float64)

    np.testing.assert_allclose(
        total.item(),
        expected.sum(),
        rtol=2e-3,
    )

    np.testing.assert_allclose(
        avg.item(),
        expected.mean(),
        rtol=2e-3,
    )

    with tf.no_grad():
        evaluation = criterion.eval()(data, y)

        assert not evaluation.requires_grad
        assert evaluation.item() == avg.item()

    avg.backward()

    assert x.grad is not None
    assert x.grad.dtype == x.dtype

    first = x.grad.numpy()

    assert np.isfinite(first).all()
    assert np.any(first)

    avg.backward(retain_graph=False)

    assert x.grad is not None

    np.testing.assert_array_equal(
        x.grad.numpy(),
        first * 2,
    )

    with pytest.raises(RuntimeError, match="released"):
        avg.backward()

    x.zero_grad()

    assert x.grad is None


@pytest.mark.parametrize("cls", LOSSES)
def test_empty(cls: type[_Loss]) -> None:
    x = tf.Tensor(np.empty((0, 2)))

    y = tf.Tensor(np.empty(0, dtype=np.int64)) if cls in (nn.NLLLoss, nn.CrossEntropyLoss) else x

    assert cls("none")(x, y).shape == y.shape
    assert cls("sum")(x, y).item() == 0

    with pytest.raises(ValueError):
        cls()(x, y)


@pytest.mark.parametrize("cls", LOSSES)
def test_half_mean(cls: type[_Loss]) -> None:
    a = np.full((70000, 2), 0.25, dtype=np.float16)
    b = np.ones_like(a)

    if cls in (nn.NLLLoss, nn.CrossEntropyLoss):
        b = np.zeros(len(a), dtype=np.int64)

        a.fill(-np.log(2))

        if cls is nn.CrossEntropyLoss:
            a[0] = [-60000, 60000]

    elif cls in (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss):
        a[0, 0] = 300 if cls is nn.MSELoss else 60000
        b[0, 0] = -a[0, 0]

    x = tf.Tensor(a, requires_grad=True)

    z = tf.Tensor(
        a.astype(np.float64),
        requires_grad=True,
    )

    target = tf.Tensor(b)

    reference_target = target if b.dtype.kind == "i" else tf.Tensor(b.astype(np.float64))

    with np.errstate(over="raise", invalid="raise"):
        loss = cls()(x, target)
        loss.backward()

    ref = cls()(z, reference_target)
    ref.backward()

    assert x.grad is not None
    assert z.grad is not None

    assert loss.dtype == x.grad.dtype == np.float16

    np.testing.assert_allclose(
        loss.item(),
        ref.item(),
        rtol=1e-3,
    )

    np.testing.assert_allclose(
        x.grad.numpy(),
        z.grad.numpy(),
        rtol=1e-3,
        atol=6e-8,
    )


@pytest.mark.parametrize("cls", LOSSES)
def test_nan_prediction(cls: type[_Loss]) -> None:
    x = tf.Tensor([[np.nan, 0.0]])

    y = tf.Tensor([0]) if cls in (nn.NLLLoss, nn.CrossEntropyLoss) else tf.Tensor([[1.0, 0.0]])

    if cls in (nn.BCELoss, nn.BCEWithLogitsLoss):
        with pytest.raises(ValueError, match="finite"):
            cls()(x, y)

    else:
        assert np.isnan(cls()(x, y).item())


def test_half_target_gradient() -> None:
    x = tf.Tensor(
        [300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float16,
        requires_grad=True,
    )

    y = tf.Tensor(
        [-300.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float16,
        requires_grad=True,
    )

    loss = nn.MSELoss()(x, y)

    loss.backward()

    assert loss.item() == float(np.float16(45000.0))

    assert x.grad is not None
    assert y.grad is not None

    assert x.grad.numpy()[0] == 150
    assert y.grad.numpy()[0] == -150
