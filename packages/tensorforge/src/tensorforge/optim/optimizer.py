from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Set

from tensorforge.nn import Parameter
from tensorforge.tensor import Tensor


class Optimizer(ABC):
    """Manage an ordered collection of distinct model parameters."""

    def __init__(self, params: Iterable[Parameter]) -> None:
        if isinstance(params, Set):
            raise TypeError("Expected an ordered iterable of parameters")

        seen: set[int] = set()
        ordered: list[Parameter] = []

        for index, param in enumerate(params):
            if not isinstance(param, Parameter):
                raise TypeError(f"Expected nn.Parameter at index {index}")

            if id(param) in seen:
                raise ValueError(f"Duplicate parameter at index {index}")

            seen.add(id(param))
            ordered.append(param)

        if not ordered:
            raise ValueError("An optimizer requires at least one parameter")

        self._params = tuple(ordered)

    @property
    def params(self) -> tuple[Parameter, ...]:
        """Return the original parameters in construction order."""
        return self._params

    def zero_grad(self) -> None:
        """Clear gradients only for parameters in this optimizer."""
        for param in self._params:
            param.zero_grad()

    def _iter_gradients(self) -> Iterator[tuple[Parameter, Tensor]]:
        """Yield trainable parameters with a current gradient, including zeros."""
        for param in self._params:
            if param.requires_grad:
                grad = param.grad

                if grad is not None:
                    yield param, grad

    @abstractmethod
    def step(self) -> None:
        """Apply one update using the current gradients."""
