"""Callable neural network components."""

from abc import ABC, abstractmethod
from typing import Any, Self

from tensorforge.tensor import Tensor


class Module(ABC):
    """A callable computation with a local training mode."""

    def __init__(self) -> None:
        self._training = True

    def _check_initialized(self) -> None:
        if "_training" not in vars(self):
            raise RuntimeError("Module subclass must call super().__init__()")

    @property
    def training(self) -> bool:
        self._check_initialized()
        return self._training

    def train(self, mode: bool = True) -> Self:
        """Set local training behavior without changing gradient recording."""
        self._check_initialized()

        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")

        self._training = mode

        return self

    def eval(self) -> Self:
        """Switch to evaluation behavior."""
        return self.train(False)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        self._check_initialized()

        return self.forward(*args, **kwargs)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        """Implement the computation in a subclass."""
        ...
