"""Internal reverse-mode graph traversal and gradient propagation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from tensorforge.tensor import NumericArray, Tensor


_enabled = ContextVar("tensorforge_grad_enabled", default=True)


def is_grad_enabled() -> bool:
    return _enabled.get()


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph recording in the current execution context."""
    token = _enabled.set(False)

    try:
        yield
    finally:
        _enabled.reset(token)


@dataclass(frozen=True, slots=True)
class Edge:
    parent: Tensor
    pullback: Callable[[NumericArray], NumericArray]
    version: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", self.parent._version)


def _topological_order(root: Tensor) -> list[Tensor]:
    order: list[Tensor] = []
    visited: set[Tensor] = set()
    stack = [(root, False)]

    while stack:
        node, expanded = stack.pop()

        if node._released:
            raise RuntimeError("Graph was released. Recompute the forward pass.")
        if expanded:
            order.append(node)
            continue
        if node in visited:
            continue

        visited.add(node)
        stack.append((node, True))
        for edge in node._edges:
            if edge.version != edge.parent._version:
                raise RuntimeError("Tensor changed after forward. Recompute the forward pass.")
            stack.append((edge.parent, False))

    return order


def sum_to_shape(gradient: NumericArray, shape: tuple[int, ...]) -> NumericArray:
    """Reverse NumPy broadcasting by summing expanded dimensions."""
    padded = (1,) * (gradient.ndim - len(shape)) + shape
    axes = tuple(
        i
        for i, (source, target) in enumerate(zip(gradient.shape, padded, strict=True))
        if target == 1 and source != 1
    )
    return cast("NumericArray", np.asarray(gradient.sum(axis=axes, keepdims=True)).reshape(shape))


def backward(root: Tensor, seed: NumericArray, *, retain_graph: bool) -> None:
    """Propagate a fresh VJP and accumulate only leaf gradients."""
    pending = {root: seed}
    leaves: dict[Tensor, NumericArray] = {}

    order = _topological_order(root)
    for node in reversed(order):
        gradient = pending.pop(node)

        if node.is_leaf:
            previous = node._grad
            total = gradient if previous is None else np.add(previous, gradient)
            leaves[node] = cast("NumericArray", np.array(total, dtype=node.dtype, copy=True, order="C"))
            continue

        for edge in node._edges:
            parent = edge.parent
            contribution = sum_to_shape(edge.pullback(gradient), parent.shape)
            contribution = cast("NumericArray", np.asarray(contribution, dtype=parent.dtype))

            if parent in pending:
                contribution = cast("NumericArray", np.asarray(np.add(pending[parent], contribution)))

            pending[parent] = contribution

    for leaf, gradient in leaves.items():
        leaf._grad = gradient

    if not retain_graph:
        for node in order:
            if node._edges:
                node._released = True
                node._edges = ()
