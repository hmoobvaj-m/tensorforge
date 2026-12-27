from math import isfinite

import numpy as np


def nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real scalar")

    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc

    if not isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")

    return result


def coefficient(name: str, value: float) -> float:
    result = nonnegative(name, value)

    if result >= 1:
        raise ValueError(f"{name} must be in [0, 1)")

    return result
