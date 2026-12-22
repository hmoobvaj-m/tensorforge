"""Callable neural network components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Container, Iterator, Mapping
from keyword import iskeyword
from typing import Any, Literal, Self

from tensorforge.nn import _state
from tensorforge.nn.parameter import Parameter
from tensorforge.tensor import Tensor


class Module(ABC):
    """A callable computation with a training mode and registered children."""

    def __init__(self) -> None:
        self._parameter_names: dict[str, None] = {}
        self._module_names: dict[str, None] = {}
        self._buffer_persistent: dict[str, bool] = {}
        self._training = True

    def _check_initialized(self) -> None:
        if "_parameter_names" not in vars(self):
            raise RuntimeError("Module subclass must call super().__init__()")

    def _validate_name(self, name: str, registry: Container[str]) -> None:
        """Validate registration names and reject attribute collisions."""
        if not isinstance(name, str):
            raise TypeError("Registration name must be a string")

        if not name.isidentifier() or name.startswith("_") or iskeyword(name):
            raise ValueError("Expected a public Python identifier")

        if name not in registry:
            if name in vars(self) or any(name in vars(cls) for cls in type(self).__mro__):
                raise AttributeError(f"Attribute already exists: {name}")

    def register_parameter(self, name: str, parameter: Parameter | None) -> None:
        """Register a local parameter or reserve an optional slot."""
        self._check_initialized()
        self._validate_name(name, self._parameter_names)

        if parameter is not None and not isinstance(parameter, Parameter):
            raise TypeError("Expected a Parameter or None")

        object.__setattr__(self, name, parameter)
        self._parameter_names[name] = None

    def register_buffer(self, name: str, tensor: Tensor | None, *, persistent: bool = True) -> None:
        """Register a tensor by reference or reserve an optional buffer slot."""
        self._check_initialized()
        self._validate_name(name, self._buffer_persistent)

        if not isinstance(persistent, bool):
            raise TypeError("persistent must be a bool")

        if isinstance(tensor, Parameter) or (tensor is not None and not isinstance(tensor, Tensor)):
            raise TypeError("Expected a non-Parameter Tensor or None")

        object.__setattr__(self, name, tensor)
        self._buffer_persistent[name] = persistent

    def _registered_modules(self) -> Iterator[Module]:
        """Walk registered links once per object without building paths."""
        stack: list[Module] = [self]
        seen: set[int] = set()

        while stack:
            node = stack.pop()

            if id(node) in seen:
                continue

            seen.add(id(node))
            yield node

            for name in node._module_names:
                child = vars(node)[name]

                if child is not None:
                    stack.append(child)

    def _reaches(self, target: Module) -> bool:
        return any(node is target for node in Module._registered_modules(self))

    def add_module(self, name: str, module: Module | None) -> None:
        """Validate a child before replacing an existing slot."""
        self._check_initialized()
        self._validate_name(name, self._module_names)

        if module is not None:
            if not isinstance(module, Module):
                raise TypeError("Expected a Module or None")

            module._check_initialized()

            if Module._reaches(module, self):
                raise ValueError("Child registration would create a cycle")

        object.__setattr__(self, name, module)
        self._module_names[name] = None

    def __setattr__(self, name: str, value: Any) -> None:
        state = vars(self)

        if name in state.get("_buffer_persistent", {}):
            self.register_buffer(name, value, persistent=self._buffer_persistent[name])

        elif isinstance(value, Parameter) or name in state.get("_parameter_names", {}):
            self.register_parameter(name, value)

        elif isinstance(value, Module) or name in state.get("_module_names", {}):
            self.add_module(name, value)

        else:
            object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        object.__delattr__(self, name)

        vars(self).get("_parameter_names", {}).pop(name, None)
        vars(self).get("_module_names", {}).pop(name, None)
        vars(self).get("_buffer_persistent", {}).pop(name, None)

    def named_children(
        self,
        *,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Module]]:
        """Yield registered immediate children in registration order."""
        self._check_initialized()

        seen: set[int] = set()

        for name in self._module_names:
            child = vars(self)[name]

            if child is None or (remove_duplicate and id(child) in seen):
                continue

            seen.add(id(child))

            yield name, child

    def children(self) -> Iterator[Module]:
        """Yield distinct immediate child modules."""
        for _, child in self.named_children():
            yield child

    def named_modules(
        self,
        *,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Module]]:
        """Visit the root and descendants in registration-order preorder."""
        self._check_initialized()

        stack: list[tuple[str, Module]] = [("", self)]
        seen: set[int] = set()

        while stack:
            path, node = stack.pop()

            if remove_duplicate and id(node) in seen:
                continue

            seen.add(id(node))

            yield path, node

            prefix = path + "." if path else ""

            for name, child in reversed(list(node.named_children(remove_duplicate=False))):
                stack.append((prefix + name, child))

    def modules(self) -> Iterator[Module]:
        """Yield the root and all distinct descendant modules."""
        for _, node in self.named_modules():
            yield node

    def named_parameters(
        self,
        *,
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Parameter]]:
        """Yield hierarchical parameter names and parameter objects."""
        yield from self._named_members("_parameter_names", recurse, remove_duplicate)

    def named_buffers(
        self, *, recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, Tensor]]:
        """Yield registered buffers, including nonpersistent ones."""
        yield from self._named_members("_buffer_persistent", recurse, remove_duplicate)

    def buffers(self, *, recurse: bool = True) -> Iterator[Tensor]:
        """Yield distinct registered buffer tensors."""
        for _, tensor in self.named_buffers(recurse=recurse):
            yield tensor

    def _named_members(
        self,
        registry: Literal["_parameter_names", "_buffer_persistent"],
        recurse: bool,
        remove_duplicate: bool,
    ) -> Iterator[tuple[str, Any]]:
        """Apply the same path and identity rules to both registries."""
        self._check_initialized()

        seen: set[int] = set()

        nodes = self.named_modules(remove_duplicate=remove_duplicate) if recurse else iter([("", self)])

        for path, node in nodes:
            prefix = path + "." if path else ""

            for name in vars(node)[registry]:
                value = vars(node)[name]

                if value is None or (remove_duplicate and id(value) in seen):
                    continue

                seen.add(id(value))

                yield prefix + name, value

    def parameters(
        self,
        *,
        recurse: bool = True,
    ) -> Iterator[Parameter]:
        """Yield distinct parameters including frozen weights."""
        for _, parameter in self.named_parameters(recurse=recurse):
            yield parameter

    def state_dict(self) -> dict[str, Tensor]:
        """Return independent snapshots of parameters and persistent buffers."""
        return _state.snapshot(self)

    def load_state_dict(self, state: Mapping[str, Tensor], *, strict: bool = True) -> _state.LoadResult:
        """Validate the supplied state before restoring existing tensors."""
        return _state.restore(self, state, strict=strict)

    def zero_grad(self) -> None:
        """Reset each distinct reachable parameter once."""
        for parameter in self.parameters():
            parameter.zero_grad()

    @property
    def training(self) -> bool:
        self._check_initialized()
        return self._training

    def train(self, mode: bool = True) -> Self:
        """Set the mode of this module and each distinct registered descendant."""
        self._check_initialized()

        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")

        for node in Module._registered_modules(self):
            node._training = mode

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
