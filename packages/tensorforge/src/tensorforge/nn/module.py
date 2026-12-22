"""Callable neural network components."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from keyword import iskeyword
from typing import Any, Self

from tensorforge.nn.parameter import Parameter
from tensorforge.tensor import Tensor


class Module(ABC):
    """A callable computation with a local training mode."""

    def __init__(self) -> None:
        self._parameter_names: dict[str, None] = {}
        self._training = True

    def _check_initialized(self) -> None:
        if "_parameter_names" not in vars(self):
            raise RuntimeError("Module subclass must call super().__init__()")

    def register_parameter(self, name: str, parameter: Parameter | None) -> None:
        """Register a local parameter or reserve an optional slot."""
        self._check_initialized()

        if not isinstance(name, str):
            raise TypeError("Parameter name must be a string")

        if not name.isidentifier() or name.startswith("_") or iskeyword(name):
            raise ValueError("Expected a public Python identifier")

        if parameter is not None and not isinstance(parameter, Parameter):
            raise TypeError("Expected a Parameter or None")

        if name not in self._parameter_names:
            if name in vars(self) or any(name in vars(cls) for cls in type(self).__mro__):
                raise AttributeError(f"Attribute already exists: {name}")

        object.__setattr__(self, name, parameter)
        self._parameter_names[name] = None

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Parameter) or name in vars(self).get("_parameter_names", {}):
            self.register_parameter(name, value)
        else:
            object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        object.__delattr__(self, name)
        vars(self).get("_parameter_names", {}).pop(name, None)

    def named_parameters(
        self,
        *,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Parameter]]:
        """Yield local names and parameters in registration order."""
        self._check_initialized()

        seen: set[int] = set()

        for name in self._parameter_names:
            value = vars(self)[name]

            if value is None or (remove_duplicate and id(value) in seen):
                continue

            seen.add(id(value))

            yield name, value

    def parameters(self) -> Iterator[Parameter]:
        """Yield each local parameter once, including frozen weights."""
        for _, parameter in self.named_parameters():
            yield parameter

    def zero_grad(self) -> None:
        """Clear gradients on each distinct local parameter."""
        for parameter in self.parameters():
            parameter.zero_grad()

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
