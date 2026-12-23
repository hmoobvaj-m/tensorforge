"""Stateless neural network operations."""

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
