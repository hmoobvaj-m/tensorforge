"""Stateless neural network operations."""

from math import isfinite
from typing import Literal

import numpy as np

from tensorforge.tensor import GELUMode, Tensor


def linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
) -> Tensor:
    """Apply an affine transform along the last axis of x."""
    if not isinstance(x, Tensor) or not isinstance(weight, Tensor):
        raise TypeError("x and weight must be tensors")

    if weight.ndim != 2 or weight.size == 0:
        raise ValueError("Expected nonempty weight of shape (out_features, in_features)")

    outputs, inputs = weight.shape

    if x.ndim == 0 or x.shape[-1] != inputs:
        raise ValueError(f"Expected last dimension {inputs}, got shape {x.shape}")

    if weight.dtype.kind != "f" or x.dtype != weight.dtype:
        raise TypeError("x and weight must have the same floating-point dtype")

    if bias is not None:
        if not isinstance(bias, Tensor) or bias.dtype != weight.dtype:
            raise TypeError("bias must be a Tensor with the weight dtype")

        if bias.shape != (outputs,):
            raise ValueError(f"Expected bias shape ({outputs},), got {bias.shape}")

    result = x.matmul(weight.transpose(1, 0))

    return result if bias is None else result + bias


def relu(x: Tensor) -> Tensor:
    """Apply element-wise ReLU."""
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.relu()


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Apply element-wise Leaky ReLU."""
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.leaky_relu(negative_slope)


def sigmoid(x: Tensor) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.tanh()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.softmax(axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.log_softmax(axis)


def gelu(x: Tensor, approximate: GELUMode = "none") -> Tensor:
    """Apply exact or tanh-approximated GELU."""
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.gelu(approximate)


def silu(x: Tensor) -> Tensor:
    """Apply the sigmoid-weighted linear unit."""
    if not isinstance(x, Tensor):
        raise TypeError("Expected a Tensor")

    return x.silu()


type Reduction = Literal["none", "sum", "mean"]


def _validate_reduction(reduction: Reduction) -> None:
    if not isinstance(reduction, str) or reduction not in ("none", "sum", "mean"):
        raise ValueError("Expected reduction 'none', 'sum' or 'mean'")


def _validate_pair(prediction: Tensor, target: Tensor, reduction: Reduction) -> None:
    _validate_reduction(reduction)

    if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
        raise TypeError("prediction and target must be tensors")

    if prediction.shape != target.shape:
        raise ValueError(f"Expected target shape {prediction.shape}, got {target.shape}")

    if prediction.dtype.kind != "f" or prediction.dtype != target.dtype:
        raise TypeError("prediction and target must have the same floating-point dtype")

    if reduction == "mean" and prediction.size == 0:
        raise ValueError("Cannot average an empty loss")


def _mean_input(x: Tensor, reduction: Reduction) -> Tensor:
    """Widen half-precision inputs before element-wise mean-loss arithmetic."""
    if reduction == "mean" and x.dtype == np.float16:
        return x._loss_cast(np.float32)

    return x


def _residual(prediction: Tensor, target: Tensor, reduction: Reduction) -> Tensor:
    _validate_pair(prediction, target, reduction)
    return _mean_input(prediction, reduction) - _mean_input(target, reduction)


def _reduce_loss(values: Tensor, reduction: Reduction, source: Tensor) -> Tensor:
    if reduction == "none":
        return values

    return values.sum() if reduction == "sum" else values.mean()._loss_cast(source.dtype)


def mse_loss(prediction: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Reduce squared errors over all elements."""
    error = _residual(prediction, target, reduction)
    return _reduce_loss(error * error, reduction, prediction)


def l1_loss(prediction: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """Reduce absolute errors over all elements."""
    return _reduce_loss(abs(_residual(prediction, target, reduction)), reduction, prediction)


def _threshold(value: float, name: Literal["beta", "delta"]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")

    if not isfinite(value) or value < 0 or (name == "delta" and value == 0):
        raise ValueError(f"Expected finite {name} {'>= 0' if name == 'beta' else '> 0'}")

    return float(value)


def smooth_l1_loss(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    beta: float = 1.0,
) -> Tensor:
    """Smooth L1 has unit slope magnitude in the tails."""
    beta = _threshold(beta, "beta")

    if beta == 0:
        return l1_loss(prediction, target, reduction)

    error = _residual(prediction, target, reduction)

    return _reduce_loss(error._robust_penalty(beta, smooth_l1=True), reduction, prediction)


def huber_loss(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    delta: float = 1.0,
) -> Tensor:
    """Huber has slope magnitude delta in the tails."""
    delta = _threshold(delta, "delta")

    error = _residual(prediction, target, reduction)

    return _reduce_loss(error._robust_penalty(delta, smooth_l1=False), reduction, prediction)


def binary_cross_entropy(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
) -> Tensor:
    """Binary cross-entropy for probabilities."""
    _validate_pair(prediction, target, reduction)

    values = _mean_input(prediction, reduction)._bce(
        _mean_input(target, reduction),
        logits=False,
    )

    return _reduce_loss(values, reduction, prediction)


def binary_cross_entropy_with_logits(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
) -> Tensor:
    """Binary cross-entropy for raw scores."""
    _validate_pair(prediction, target, reduction)

    values = _mean_input(prediction, reduction)._bce(
        _mean_input(target, reduction),
        logits=True,
    )

    return _reduce_loss(values, reduction, prediction)


def _validate_ignore_index(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("ignore_index must be an integer")


def _class_axis(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction,
    ignore_index: int,
) -> int:
    """Validate class-index inputs and return the class dimension."""
    _validate_reduction(reduction)
    _validate_ignore_index(ignore_index)

    if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
        raise TypeError("prediction and target must be tensors")

    if prediction.dtype.kind != "f" or target.dtype.kind not in "iu":
        raise TypeError("Expected floating predictions and integer targets")

    if prediction.ndim == 0:
        raise ValueError("Expected a class dimension")

    axis = 0 if prediction.ndim == 1 else 1
    shape = prediction.shape

    if shape[axis] == 0:
        raise ValueError("Class dimension cannot be empty")

    expected = shape[:axis] + shape[axis + 1 :]

    if target.shape != expected:
        raise ValueError(f"Expected target shape {expected}, got {target.shape}")

    return axis


def nll_loss(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    ignore_index: int = -100,
) -> Tensor:
    """Select negative log probabilities for integer class labels."""
    axis = _class_axis(prediction, target, reduction, ignore_index)

    return prediction._nll(target, axis, ignore_index, reduction)


def cross_entropy(
    prediction: Tensor,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    ignore_index: int = -100,
) -> Tensor:
    """Compute cross-entropy from raw logits and integer labels."""
    axis = _class_axis(prediction, target, reduction, ignore_index)

    logits = _mean_input(prediction, reduction)

    result = logits.log_softmax(axis)._nll(
        target,
        axis,
        ignore_index,
        reduction,
    )

    return result._loss_cast(prediction.dtype)
