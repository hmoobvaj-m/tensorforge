"""Regression loss modules."""

from tensorforge.nn import functional as F
from tensorforge.nn.module import Module
from tensorforge.tensor import Tensor


class _Loss(Module):
    def __init__(self, reduction: F.Reduction = "mean") -> None:
        super().__init__()
        F._validate_reduction(reduction)
        self.reduction: F.Reduction = reduction


class MSELoss(_Loss):
    """Squared error with configurable reduction."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.mse_loss(prediction, target, self.reduction)


class L1Loss(_Loss):
    """Absolute error with configurable reduction."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.l1_loss(prediction, target, self.reduction)
