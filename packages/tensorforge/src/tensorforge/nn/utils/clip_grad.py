"""Clip accumulated gradients before optimizer steps."""

from collections.abc import Iterable
from math import hypot, isfinite, sqrt
from sys import float_info
from typing import cast

import numpy as np

from tensorforge.nn.parameter import Parameter
from tensorforge.tensor import NumericArray

type Parameters = Parameter | Iterable[Parameter]
type Gradients = list[tuple[Parameter, NumericArray]]


def _limit(value: float) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("Expected a real clipping limit")

    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Limit exceeds float64 range") from exc

    if not isfinite(result) or result < 0:
        raise ValueError("Clipping limit must be finite and nonnegative")

    return result


def _collect(parameters: Parameters) -> Gradients:
    seen: set[int] = set()
    result: Gradients = []

    for p in (parameters,) if isinstance(parameters, Parameter) else parameters:
        if not isinstance(p, Parameter):
            raise TypeError("Expected nn.Parameter")

        if id(p) in seen or not p.requires_grad or p._grad is None:
            continue

        seen.add(id(p))

        if not np.isfinite(p._grad).all():
            raise FloatingPointError("Nonfinite gradient")

        result.append((p, p._grad))

    return result


def _norm(g: NumericArray) -> float:
    peak = float(np.max(np.abs(g), initial=0))

    if not peak:
        return 0.0

    scaled = np.divide(g, peak, dtype=np.float64)

    return peak * sqrt(float(np.sum(np.square(scaled))))


def _apply(
    grads: Gradients,
    limit: float,
    denominator: float | None,
) -> None:
    pending: Gradients = []

    for p, g in grads:
        work = g.astype(np.float64)

        if denominator is None:
            np.clip(work, -limit, limit, out=work)

        elif limit / denominator < float_info.min:
            # Avoid losing a representable update to an underflowing ratio.
            work /= denominator
            work *= limit

        else:
            work *= limit / denominator

        pending.append(
            (
                p,
                cast(
                    NumericArray,
                    work.astype(g.dtype, copy=False),
                ),
            )
        )

    for p, candidate in pending:
        p._grad = candidate


def clip_grad_norm_(
    parameters: Parameters,
    max_norm: float,
) -> float:
    """Clip the global L2 norm and return the original norm."""
    limit = _limit(max_norm)

    grads = _collect(parameters)

    with np.errstate(
        under="ignore",
        over="raise",
        invalid="raise",
    ):
        total = hypot(*(_norm(g) for _, g in grads))

        if not isfinite(total):
            raise FloatingPointError("Gradient norm exceeds float64 range")

        denominator = total + 1e-6

        if total and limit < denominator:
            _apply(grads, limit, denominator)

    return total


def clip_grad_value_(
    parameters: Parameters,
    clip_value: float,
) -> None:
    """Clamp gradient elements to the symmetric interval around zero."""
    limit = _limit(clip_value)

    with np.errstate(
        under="ignore",
        over="raise",
        invalid="raise",
    ):
        _apply(_collect(parameters), limit, None)
