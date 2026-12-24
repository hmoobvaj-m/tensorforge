"""Ordered neural network containers."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Self, overload

from tensorforge.nn.module import Module
from tensorforge.tensor import Tensor


class _OrderedModules(Module):
    """Use the child registry for order, including repeated objects."""

    def __iter__(self) -> Iterator[Module]:
        """Yield every registered occurrence in execution order."""
        for _, child in self.named_children(remove_duplicate=False):
            yield child

    def __len__(self) -> int:
        """Return the number of registered execution slots."""
        return len(self._module_names)

    def _key_at(self, index: int) -> str:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Expected an integer layer index")

        return tuple(self._module_names)[index]

    def __getitem__(self, index: int) -> Module:
        """Retrieve a module by its registered position."""
        return vars(self)[self._key_at(index)]


class Sequential(_OrderedModules):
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

    def forward(self, x: Tensor) -> Tensor:
        """Apply each child to the preceding tensor output."""
        if not isinstance(x, Tensor):
            raise TypeError("Expected a Tensor")

        for layer in self:
            x = layer(x)

            if not isinstance(x, Tensor):
                raise TypeError("Sequential children must return a Tensor")

        return x


class ModuleList(_OrderedModules):
    """Register layers in order and let the parent choose when to call them."""

    def __init__(self, modules: Iterable[Module] = ()) -> None:
        super().__init__()
        self.extend(modules)

    def add_module(self, name: str, module: Module | None) -> None:
        """Preserve continuous positional registration names."""
        if module is None:
            raise TypeError("ModuleList requires a Module in every slot")

        if name not in self._module_names and name != f"layer_{len(self)}":
            raise ValueError("Use append() to register the next layer")

        super().add_module(name, module)

    def append(self, module: Module) -> Self:
        """Register one module at the end of the collection."""
        self.add_module(f"layer_{len(self)}", module)
        return self

    def extend(self, modules: Iterable[Module]) -> Self:
        """Snapshot the iterable first, including for self-extension."""
        pending = tuple(modules)

        start = len(self)

        try:
            for module in pending:
                self.append(module)

        except Exception:
            for i in range(len(self) - 1, start - 1, -1):
                super().__delattr__(f"layer_{i}")

            raise

        return self

    def __setitem__(self, index: int, module: Module) -> None:
        """Replace an existing registration while preserving its position."""
        self.add_module(self._key_at(index), module)

    def __delitem__(self, index: int) -> None:
        """Remove a registered module by position."""
        delattr(self, self._key_at(index))

    def __delattr__(self, name: str) -> None:
        if name not in self._module_names:
            super().__delattr__(name)
            return

        # Shift references without mutating the individual layers.
        for i in range(tuple(self._module_names).index(name), len(self) - 1):
            object.__setattr__(
                self,
                f"layer_{i}",
                vars(self)[f"layer_{i + 1}"],
            )

        super().__delattr__(f"layer_{len(self) - 1}")

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        raise NotImplementedError("ModuleList has no forward pass. Call its layers explicitly.")
