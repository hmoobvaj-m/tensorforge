"""Shared versioned optimizer snapshot validation."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tensorforge.nn import Parameter
from tensorforge.optim.optimizer import Optimizer

type Names = Iterable[tuple[str, Parameter]] | None
type Snapshot = dict[str, Any]


def fields(value: Any, *keys: str) -> Snapshot:
    if type(value) is not dict or value.keys() != set(keys):
        raise ValueError(f"Expected optimizer fields {keys}")

    return value


def layout(
    opt: Optimizer,
    names: Names,
) -> list[tuple[str | None, tuple[int, ...], str, bool]]:
    labels: dict[int, str] = {}

    if names is not None:
        used: set[str] = set()

        for name, p in names:
            if type(name) is not str or not name or name in used or id(p) in labels:
                raise ValueError("Expected unique parameter names and identities")

            labels[id(p)] = name
            used.add(name)

        if not labels.keys() >= {id(p) for p in opt.params}:
            raise ValueError("Missing optimizer parameter name")

    return [(labels.get(id(p)), p.shape, p.dtype.str, p.requires_grad) for p in opt.params]


def pack(
    opt: Optimizer,
    names: Names,
    config: Snapshot,
    slots: list[Any],
) -> Snapshot:
    return dict(
        version=1,
        optimizer=type(opt).__name__,
        config=config,
        layout=layout(opt, names),
        slots=slots,
    )


def unpack(
    opt: Optimizer,
    data: Snapshot,
    names: Names,
    *keys: str,
) -> tuple[Snapshot, list[Any]]:
    fields(data, "version", "optimizer", "config", "layout", "slots")

    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Unsupported optimizer version")

    if type(data["optimizer"]) is not str or data["optimizer"] != type(opt).__name__:
        raise ValueError("Optimizer type mismatch")

    expected = layout(opt, names)
    saved = data["layout"]

    if type(saved) is not list or len(saved) != len(expected):
        raise ValueError("Invalid parameter count")

    for item, target in zip(saved, expected, strict=True):
        if type(item) is not tuple or len(item) != 4:
            raise ValueError("Invalid parameter metadata")

        name, shape, dtype, trainable = item

        if (
            type(name) is not type(target[0])
            or type(shape) is not tuple
            or any(type(n) is not int for n in shape)
            or type(dtype) is not str
            or type(trainable) is not bool
            or item != target
        ):
            raise ValueError("Parameter layout mismatch")

    slots = data["slots"]

    if type(slots) is not list or len(slots) != len(expected):
        raise ValueError("Invalid optimizer slot count")

    return fields(data["config"], *keys), slots


def array(value: Any, p: Parameter) -> NDArray[np.float64]:
    if type(value) is not np.ndarray or value.shape != p.shape or value.dtype != np.float64:
        raise ValueError("Invalid optimizer buffer shape or dtype")

    if not np.isfinite(value).all():
        raise ValueError("Nonfinite optimizer buffer")

    return value.copy()
