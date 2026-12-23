"""Ordered neural network containers."""

from collections.abc import Iterator, Mapping
from typing import overload

from tensorforge.nn.module import Module
from tensorforge.tensor import Tensor


class Sequential(Module):
    """Pass one tensor through every registered child in order."""

    @overload
    def __init__(self, *layers: Module) -> None: ...

    @overload
    def __init__(self, layers: Mapping[str, Module], /) -> None: ...

    def __init__(self, *layers: Module | Mapping[str, Module]) -> None:
        super().__init__()

        if len(layers) == 1 and isinstance(layers[0], Mapping):
            for name, child in layers[0].items():
                self.add_module(name, child)

        else:
            for i, layer in enumerate(layers):
                if not isinstance(layer, Module):
                    raise TypeError("Expected modules or one mapping of named modules")

                self.add_module(f"layer_{i}", layer)

    def add_module(self, name: str, module: Module | None) -> None:
        """Register an executable child module."""
        if module is None:
            raise TypeError("Sequential requires a Module in every slot")

        super().add_module(name, module)

    def __iter__(self) -> Iterator[Module]:
        """Yield every registered occurrence in execution order."""
        for _, child in self.named_children(remove_duplicate=False):
            yield child

    def __len__(self) -> int:
        """Return the number of registered execution slots."""
        return len(self._module_names)

    def __getitem__(self, index: int) -> Module:
        """Retrieve a module by its position in the execution order."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Expected an integer layer index")

        return tuple(self)[index]

    def forward(self, x: Tensor) -> Tensor:
        """Apply each child to the preceding tensor output."""
        if not isinstance(x, Tensor):
            raise TypeError("Expected a Tensor")

        for layer in self:
            x = layer(x)

            if not isinstance(x, Tensor):
                raise TypeError("Sequential children must return a Tensor")

        return x
