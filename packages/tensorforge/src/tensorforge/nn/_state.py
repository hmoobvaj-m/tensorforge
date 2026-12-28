"""In-memory module snapshots and validated restoration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tensorforge.tensor import NumericArray, Tensor

if TYPE_CHECKING:
    from tensorforge.nn.module import Module


@dataclass(frozen=True, slots=True)
class LoadResult:
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def _targets(root: Module) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}

    for path, node in root.named_modules(remove_duplicate=False):
        prefix = path + "." if path else ""

        buffers = (k for k, keep in node._buffer_persistent.items() if keep)

        for name in (*node._parameter_names, *buffers):
            value = vars(node)[name]

            if value is not None:
                result[prefix + name] = value

    return result


def snapshot(root: Module) -> dict[str, Tensor]:
    return {key: value.detach() for key, value in _targets(root).items()}


def restore(root: Module, state: Mapping[str, Tensor], *, strict: bool) -> LoadResult:
    report, plan = prepare(root, state, strict=strict)

    apply(plan)

    return report


type Plan = dict[int, tuple[str, Tensor, NumericArray]]


def prepare(
    root: Module,
    state: Mapping[str, Tensor],
    *,
    strict: bool,
) -> tuple[LoadResult, Plan]:
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    if not isinstance(state, Mapping):
        raise TypeError("Expected a state mapping")

    entries = dict(state)

    if any(not isinstance(key, str) for key in entries):
        raise TypeError("State keys must be strings")

    targets = _targets(root)

    report = LoadResult(
        tuple(k for k in targets if k not in entries),
        tuple(k for k in entries if k not in targets),
    )

    if strict and (report.missing_keys or report.unexpected_keys):
        raise ValueError(f"State key mismatch: {report}")

    # Copy every source before the first write, including live model tensors.
    plan: dict[int, tuple[str, Tensor, NumericArray]] = {}

    for key, dest in targets.items():
        if key not in entries:
            continue

        src = entries[key]

        if not isinstance(src, Tensor):
            raise TypeError(f"{key}: expected Tensor")

        if not dest.is_leaf:
            raise ValueError(f"{key}: destination must be a leaf")

        if src.shape != dest.shape:
            raise ValueError(f"{key}: expected shape {dest.shape}, got {src.shape}")

        if src.dtype != dest.dtype:
            raise TypeError(f"{key}: expected dtype {dest.dtype}, got {src.dtype}")

        data = src.numpy()

        previous = plan.get(id(dest))

        if previous is not None:
            if previous[2].tobytes() != data.tobytes():
                raise ValueError(f"Conflicting values for {previous[0]} and {key}")

            continue

        plan[id(dest)] = (key, dest, data)

    return report, plan


def apply(plan: Plan) -> None:
    for _, dest, data in plan.values():
        dest._replace_data(data)
