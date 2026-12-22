"""Local vector-Jacobian products for arithmetic and tensor transformations."""

from __future__ import annotations

from collections.abc import Callable
from operator import index
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from tensorforge.tensor import NumericArray


def _array(value: ArrayLike) -> NumericArray:
    return cast("NumericArray", np.asarray(value))


def negative_pullback(gradient: NumericArray) -> NumericArray:
    return _array(np.negative(gradient))


def _power_base_factor(base: NumericArray, exponent: NumericArray, output: NumericArray) -> NumericArray:
    factor = np.zeros_like(output)
    active = exponent != 0

    np.power(base, np.subtract(exponent, 1), out=factor, where=active)
    np.multiply(factor, exponent, out=factor, where=active)

    return factor


def _power_exponent_factor(base: NumericArray, exponent: NumericArray, output: NumericArray) -> NumericArray:
    log_base = np.zeros_like(output)
    np.log(base, out=log_base, where=(base != 0) | (exponent < 0))

    return _array(np.multiply(output, log_base))


def binary_pullback(
    op: np.ufunc, left: ArrayLike, right: ArrayLike, output: NumericArray, *, wrt_left: bool
) -> Callable[[NumericArray], NumericArray]:
    """Create a pullback for one mathematical operand of an arithmetic operation."""
    if op is np.add:
        return lambda gradient: gradient

    if op is np.subtract:
        return (lambda gradient: gradient) if wrt_left else negative_pullback

    if op is np.multiply:
        factor = np.asarray(right if wrt_left else left, dtype=output.dtype)
        return lambda gradient: _array(np.multiply(gradient, factor))

    if op is np.true_divide:
        denominator = np.asarray(right, dtype=output.dtype)

        if wrt_left:
            return lambda gradient: _array(np.true_divide(gradient, denominator))

        return lambda gradient: _array(
            np.negative(np.multiply(np.true_divide(gradient, denominator), output))
        )

    if op is np.power:
        base = _array(np.asarray(left, dtype=output.dtype))
        exponent = _array(np.asarray(right, dtype=output.dtype))

        if wrt_left:
            return lambda gradient: _array(np.multiply(gradient, _power_base_factor(base, exponent, output)))

        return lambda gradient: _array(np.multiply(gradient, _power_exponent_factor(base, exponent, output)))

    raise NotImplementedError(f"Gradient tracking for {op.__name__} is not implemented")


def reshape_pullback(shape: tuple[int, ...]) -> Callable[[NumericArray], NumericArray]:
    """Restore the input dimensions while preserving logical element order."""
    return lambda gradient: gradient.reshape(shape, order="C")


def transpose_pullback(axes: tuple[int, ...], ndim: int) -> Callable[[NumericArray], NumericArray]:
    """Invert the axis order already validated by the forward transpose."""
    permutation = axes or tuple(reversed(range(ndim)))
    inverse = [0] * ndim
    for output_axis, input_axis in enumerate(permutation):
        # Python indexing accepts the same negative axes as the forward pass.
        inverse[index(input_axis)] = output_axis
    order = tuple(inverse)
    return lambda gradient: gradient.transpose(order)
