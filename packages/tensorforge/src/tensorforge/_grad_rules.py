"""Local vector-Jacobian products for tensor operations."""

from __future__ import annotations

from collections.abc import Callable
from operator import index
from types import EllipsisType
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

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


def reduction_pullback(
    op: str,
    x: NumericArray,
    y: NumericArray,
    axes: tuple[int, ...] | None,
) -> Callable[[NumericArray], NumericArray]:
    """Restore singleton axes before broadcasting a reduction gradient."""
    dims = tuple(range(x.ndim)) if axes is None else axes
    kept = list(x.shape)

    for axis in dims:
        kept[axis] = 1

    shape = tuple(kept)

    def pullback(g: NumericArray) -> NumericArray:
        seed = g.reshape(shape)

        if op == "sum":
            return np.broadcast_to(seed, x.shape)

        if op == "mean":
            count = np.prod([x.shape[i] for i in dims], dtype=np.int64)

            if count == 0:
                return np.zeros_like(x)

            return np.broadcast_to(seed / count, x.shape)

        extreme = y.reshape(shape)
        mask = x == extreme
        ties = mask.sum(axis=dims, keepdims=True)
        share = seed / np.maximum(ties, 1)

        return _array(np.where(np.isnan(extreme), np.nan, np.where(mask, share, 0)))

    return pullback


def matmul_pullback(
    a: NumericArray,
    b: NumericArray,
    *,
    left: bool,
) -> Callable[[NumericArray], NumericArray]:
    """Promote vectors to matrices and undo only the synthetic dimensions."""
    x = a[None, :] if a.ndim == 1 else a
    y = b[:, None] if b.ndim == 1 else b

    batch = np.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    shape = batch + (x.shape[-2], y.shape[-1])

    def pullback(g: NumericArray) -> NumericArray:
        seed = g.reshape(shape)

        if left:
            dx = np.matmul(seed, y.swapaxes(-1, -2))
            return dx.squeeze(-2) if a.ndim == 1 else dx

        dy = np.matmul(x.swapaxes(-1, -2), seed)
        return dy.squeeze(-1) if b.ndim == 1 else dy

    return pullback


def rectifier_pullback(x: NumericArray, slope: float | None) -> Callable[[NumericArray], NumericArray]:
    """Cache only the mask and scalar needed by the backward pass."""
    mask = x <= 0 if slope is None else ~(x > 0)

    def pullback(gradient: NumericArray) -> NumericArray:
        if slope is None:
            return _array(np.where(mask, 0, gradient))

        result = gradient.copy()
        np.multiply(gradient, slope, out=result, where=mask)
        return result

    return pullback


def sigmoid_pullback(y: NumericArray) -> Callable[[NumericArray], NumericArray]:
    def pullback(gradient: NumericArray) -> NumericArray:
        return _array(gradient * (y * (1 - y)))

    return pullback


def tanh_pullback(y: NumericArray) -> Callable[[NumericArray], NumericArray]:
    def pullback(gradient: NumericArray) -> NumericArray:
        return _array(gradient * (1 - y * y))

    return pullback


def softmax_pullback(
    probs: NumericArray,
    axis: int,
    *,
    log: bool,
) -> Callable[[NumericArray], NumericArray]:
    """Apply the transposed Jacobian without materializing it."""

    def pullback(gradient: NumericArray) -> NumericArray:
        g = np.atleast_1d(gradient).astype(probs.dtype, copy=False)

        if log:
            dx = g - probs * g.sum(axis=axis, keepdims=True)
        else:
            dx = probs * (g - (g * probs).sum(axis=axis, keepdims=True))

        return _array(dx.reshape(gradient.shape))

    return pullback


def gelu_pullback(
    x: NumericArray,
    gate: NumericArray,
    use_tanh: bool,
) -> Callable[[NumericArray], NumericArray]:
    """Save the local derivative for repeated backward calls."""

    if use_tanh:
        slope = float(np.sqrt(2 / np.pi)) * (1 + 3 * 0.044715 * x * x)

        derivative = gate + x * (2 * gate * (1 - gate)) * slope

    else:
        derivative = gate + x * np.exp(-0.5 * x * x) / float(np.sqrt(2 * np.pi))

    def pullback(gradient: NumericArray) -> NumericArray:
        return _array(gradient * derivative)

    return pullback


def abs_pullback(data: NumericArray) -> Callable[[NumericArray], NumericArray]:
    """Choose the zero subgradient at the origin."""
    sign = np.sign(data)
    return lambda gradient: _array(gradient * sign)


def robust_pullback(data: NumericArray, scale: NumericArray) -> Callable[[NumericArray], NumericArray]:
    """Save the signed slope of the piecewise loss."""
    slope = np.sign(data) * scale
    return lambda gradient: _array(gradient * slope)


def bce_pullback(slope: ArrayLike) -> Callable[[NumericArray], NumericArray]:
    """Apply a saved local derivative to an upstream gradient."""
    saved = _array(slope)
    return lambda gradient: _array(gradient * saved)


def nll_pullback(
    shape: tuple[int, ...],
    axis: int,
    indices: NDArray[np.intp],
    valid: NDArray[np.bool_],
    divisor: int,
) -> Callable[[NumericArray], NumericArray]:
    """Each target position writes to one unique class coordinate."""

    def pullback(gradient: NumericArray) -> NumericArray:
        result = np.zeros(shape, dtype=gradient.dtype)

        seed = np.where(valid, gradient, 0).astype(np.float64)

        np.put_along_axis(
            result,
            indices,
            np.expand_dims(-seed / divisor, axis),
            axis=axis,
        )

        return _array(result)

    return pullback


BasicIndex = tuple[int | slice | EllipsisType | None, ...]


def indexing_pullback(shape: tuple[int, ...], key: BasicIndex) -> Callable[[NumericArray], NumericArray]:
    def backward(gradient: NumericArray) -> NumericArray:
        result = np.zeros(shape, dtype=gradient.dtype)
        result[key] = gradient
        return result

    return backward


def stack_pullback(axis: int, position: int) -> Callable[[NumericArray], NumericArray]:
    key = (slice(None),) * axis + (position,)

    def backward(gradient: NumericArray) -> NumericArray:
        return _array(gradient[key])

    return backward
