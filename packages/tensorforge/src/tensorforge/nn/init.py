"""Floating-point parameter initialization with explicit NumPy generators."""

from math import hypot, isfinite, prod, sqrt
from typing import Literal, cast

import numpy as np

from tensorforge.nn.parameter import Parameter
from tensorforge.tensor import NumericArray

Mode = Literal["fan_in", "fan_out"]
Generator = np.random.Generator


def _number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("Expected a real scalar")

    x = float(value)

    if not isfinite(x):
        raise ValueError("Expected a finite scalar")

    return x


def _check(p: Parameter) -> None:
    if not isinstance(p, Parameter):
        raise TypeError("Expected a Parameter")


def _rng(generator: Generator | None) -> Generator:
    if generator is None:
        return np.random.default_rng()

    if not isinstance(generator, Generator):
        raise TypeError("Expected a NumPy Generator")

    return generator


def _commit(p: Parameter, values: np.ndarray) -> Parameter:
    with np.errstate(over="ignore", invalid="ignore"):
        data = values.astype(p.dtype, copy=False)

    if not np.isfinite(data).all():
        raise ValueError("Nonfinite result in destination dtype")

    p._replace_data(cast(NumericArray, data))

    return p


def constant_(p: Parameter, value: float) -> Parameter:
    """Fill a parameter with a finite scalar."""
    _check(p)

    return _commit(p, np.full(p.shape, _number(value)))


def zeros_(p: Parameter) -> Parameter:
    """Fill a parameter with zeros."""
    return constant_(p, 0.0)


def ones_(p: Parameter) -> Parameter:
    """Fill a parameter with ones."""
    return constant_(p, 1.0)


def uniform_(
    p: Parameter,
    a: float = 0,
    b: float = 1,
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Sample parameter values from a uniform distribution."""
    _check(p)

    a, b = _number(a), _number(b)

    if a > b:
        raise ValueError("Expected a <= b")

    return _commit(
        p,
        _rng(generator).uniform(a, b, size=p.shape),
    )


def normal_(
    p: Parameter,
    mean: float = 0,
    std: float = 1,
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Sample parameter values from a normal distribution."""
    _check(p)

    mean, std = _number(mean), _number(std)

    if std < 0:
        raise ValueError("Expected nonnegative std")

    return _commit(
        p,
        _rng(generator).normal(mean, std, size=p.shape),
    )


def calculate_gain(
    nonlinearity: str,
    param: float | None = None,
) -> float:
    """Return an activation-dependent initialization gain."""
    if nonlinearity in (
        "linear",
        "sigmoid",
        "conv1d",
        "conv2d",
        "conv3d",
    ):
        return 1.0

    if nonlinearity == "tanh":
        return 5 / 3

    if nonlinearity == "relu":
        return sqrt(2)

    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else _number(param)

        return sqrt(2) / hypot(1, slope)

    raise ValueError(f"Unsupported nonlinearity: {nonlinearity}")


def _fans(p: Parameter) -> tuple[int, int]:
    _check(p)

    if p.ndim < 2 or p.size == 0:
        raise ValueError("Expected nonempty weights with at least two dimensions")

    area = prod(p.shape[2:])

    return p.shape[1] * area, p.shape[0] * area


def _xavier_std(p: Parameter, gain: float) -> float:
    fan_in, fan_out = _fans(p)

    return _number(gain) * sqrt(2 / (fan_in + fan_out))


def xavier_uniform_(
    p: Parameter,
    gain: float = 1,
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Apply Xavier uniform initialization."""
    bound = sqrt(3) * _xavier_std(p, gain)

    return uniform_(
        p,
        -bound,
        bound,
        generator=generator,
    )


def xavier_normal_(
    p: Parameter,
    gain: float = 1,
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Apply Xavier normal initialization."""
    return normal_(
        p,
        std=_xavier_std(p, gain),
        generator=generator,
    )


def _kaiming_std(
    p: Parameter,
    a: float,
    mode: Mode,
    nonlinearity: str,
) -> float:
    fan_in, fan_out = _fans(p)

    if mode not in ("fan_in", "fan_out"):
        raise ValueError("Expected fan_in or fan_out")

    fan = fan_in if mode == "fan_in" else fan_out

    return calculate_gain(nonlinearity, a) / sqrt(fan)


def kaiming_uniform_(
    p: Parameter,
    a: float = 0,
    mode: Mode = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Apply Kaiming uniform initialization."""
    bound = sqrt(3) * _kaiming_std(
        p,
        a,
        mode,
        nonlinearity,
    )

    return uniform_(
        p,
        -bound,
        bound,
        generator=generator,
    )


def kaiming_normal_(
    p: Parameter,
    a: float = 0,
    mode: Mode = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    generator: Generator | None = None,
) -> Parameter:
    """Apply Kaiming normal initialization."""
    return normal_(
        p,
        std=_kaiming_std(p, a, mode, nonlinearity),
        generator=generator,
    )
