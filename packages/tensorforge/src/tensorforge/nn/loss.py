"""Loss modules."""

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


class SmoothL1Loss(_Loss):
    def __init__(self, reduction: F.Reduction = "mean", *, beta: float = 1.0) -> None:
        super().__init__(reduction)
        self.beta = F._threshold(beta, "beta")

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.smooth_l1_loss(prediction, target, self.reduction, beta=self.beta)


class HuberLoss(_Loss):
    def __init__(self, reduction: F.Reduction = "mean", *, delta: float = 1.0) -> None:
        super().__init__(reduction)
        self.delta = F._threshold(delta, "delta")

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.huber_loss(prediction, target, self.reduction, delta=self.delta)


class BCELoss(_Loss):
    """Binary cross-entropy for probabilities."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy(prediction, target, self.reduction)


class BCEWithLogitsLoss(_Loss):
    """Binary cross-entropy for raw scores."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(prediction, target, self.reduction)


class _ClassIndexLoss(_Loss):
    """Shared configuration for integer class targets."""

    def __init__(
        self,
        reduction: F.Reduction = "mean",
        *,
        ignore_index: int = -100,
    ) -> None:
        super().__init__(reduction)
        F._validate_ignore_index(ignore_index)
        self.ignore_index = ignore_index


class NLLLoss(_ClassIndexLoss):
    """Negative log-likelihood for class indices."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.nll_loss(
            prediction,
            target,
            self.reduction,
            ignore_index=self.ignore_index,
        )


class CrossEntropyLoss(_ClassIndexLoss):
    """Multiclass cross-entropy from raw logits."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return F.cross_entropy(
            prediction,
            target,
            self.reduction,
            ignore_index=self.ignore_index,
        )
