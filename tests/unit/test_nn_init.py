from typing import Any, cast

import numpy as np
import pytest
from tensorforge import Tensor, nn
from tensorforge.nn import init


@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64],
)
@pytest.mark.parametrize("tracked", [False, True])
def test_identity(dtype: Any, tracked: bool) -> None:
    p = nn.Parameter(
        np.zeros((3, 4), dtype=dtype),
        requires_grad=tracked,
    )

    assert init.ones_(p) is p

    assert p.is_leaf
    assert p.requires_grad is tracked
    assert p.dtype == dtype

    np.testing.assert_array_equal(
        p.numpy(),
        np.ones((3, 4), dtype=dtype),
        strict=True,
    )

    assert init.zeros_(p) is p

    assert not p.numpy().any()


def test_version() -> None:
    p = nn.Parameter(2.0)

    old = p * p

    old.backward()

    assert p.grad is not None

    init.constant_(p, 5)

    assert p.grad is None

    with pytest.raises(RuntimeError, match="Recompute"):
        old.backward()

    (p * p).backward()

    grad = p.grad

    assert grad is not None and grad.item() == 10


def test_stream() -> None:
    p = nn.Parameter([0.0, 0.0])

    g = np.random.default_rng(42)
    oracle = np.random.default_rng(42)

    init.uniform_(p, -2, 3, generator=g)

    np.testing.assert_array_equal(
        p.numpy(),
        oracle.uniform(-2, 3, 2),
    )

    init.normal_(p, 1, 4, generator=g)

    np.testing.assert_array_equal(
        p.numpy(),
        oracle.normal(1, 4, 2),
    )

    assert init.normal_(p, std=0).numpy().tolist() == [0, 0]


@pytest.mark.parametrize(
    "shape",
    [(), (4,), (0, 3)],
)
def test_invalid_fans(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        init.xavier_normal_(nn.Parameter(np.zeros(shape)))


def test_errors_preserve_graph() -> None:
    p = nn.Parameter(2.0, dtype=np.float16)

    loss = p * p

    with pytest.raises(TypeError):
        init.zeros_(cast(Any, Tensor(1.0)))

    with pytest.raises(TypeError):
        init.constant_(p, True)

    with pytest.raises(TypeError):
        init.normal_(p, generator=cast(Any, 1))

    with pytest.raises(ValueError):
        init.uniform_(p, 2, 1)

    with pytest.raises(ValueError):
        init.normal_(p, std=-1)

    with pytest.raises(ValueError):
        init.constant_(p, np.nan)

    with pytest.raises(ValueError):
        init.constant_(p, 1e10)

    with pytest.raises(ValueError):
        init.calculate_gain("unknown")

    with pytest.raises(ValueError):
        init.kaiming_normal_(
            nn.Parameter([[1.0]]),
            mode=cast(Any, "bad"),
        )

    loss.backward()

    assert p.grad is not None
    assert p.grad.item() == 4


@pytest.mark.parametrize(
    "shape",
    [(256, 512), (128, 64, 3, 3)],
)
@pytest.mark.parametrize(
    "family",
    ["xavier", "kaiming"],
)
@pytest.mark.parametrize(
    "distribution",
    ["uniform", "normal"],
)
def test_variance(
    shape: tuple[int, ...],
    family: str,
    distribution: str,
) -> None:
    p = nn.Parameter(np.zeros(shape, dtype=np.float32))

    fn = getattr(init, f"{family}_{distribution}_")

    assert (
        fn(
            p,
            generator=np.random.default_rng(71),
        )
        is p
    )

    fan_in, fan_out = (512, 256) if len(shape) == 2 else (576, 1152)

    var = 2 / (fan_in + fan_out) if family == "xavier" else 2 / fan_in

    x = p.numpy()

    assert abs(float(x.mean())) < 0.02 * np.sqrt(var)

    assert float(x.var()) == pytest.approx(
        var,
        rel=0.03,
    )

    if distribution == "uniform":
        assert np.abs(x).max() <= np.sqrt(3 * var) + 1e-7


def test_fan_out() -> None:
    p = nn.Parameter(np.zeros((64, 3, 3, 3)))

    init.kaiming_normal_(
        p,
        a=0.2,
        mode="fan_out",
        generator=np.random.default_rng(9),
    )

    std = np.sqrt(2 / (1.04 * 576))

    np.testing.assert_allclose(
        p.numpy(),
        np.random.default_rng(9).normal(
            0,
            std,
            p.shape,
        ),
    )
