"""TensorForge: a lightweight deep learning framework built from first principles."""

from tensorforge._autograd import is_grad_enabled, no_grad
from tensorforge.tensor import Tensor

__all__ = ["Tensor", "is_grad_enabled", "no_grad"]
