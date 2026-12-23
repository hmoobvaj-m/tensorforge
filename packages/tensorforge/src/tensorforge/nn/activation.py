"""Parameter-free activation modules."""

from tensorforge.nn import functional
from tensorforge.nn.module import Module
from tensorforge.tensor import Tensor, _softmax_axis, _validate_slope


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.relu(x)


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = _validate_slope(negative_slope)

    def forward(self, x: Tensor) -> Tensor:
        return functional.leaky_relu(x, self.negative_slope)


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.sigmoid(x)


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return functional.tanh(x)


class Softmax(Module):
    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = _softmax_axis(axis)

    def forward(self, x: Tensor) -> Tensor:
        return functional.softmax(x, self.axis)


class LogSoftmax(Module):
    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = _softmax_axis(axis)

    def forward(self, x: Tensor) -> Tensor:
        return functional.log_softmax(x, self.axis)
