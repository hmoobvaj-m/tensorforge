"""SafeTensors training snapshots for the built-in optimizers."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tensorforge import _checkpoint as codec
from tensorforge.nn import Module
from tensorforge.nn import _state as modules
from tensorforge.optim import SGD, Adam, AdamW
from tensorforge.optim import _state as snapshots
from tensorforge.tensor import Tensor

type Supported = SGD | Adam | AdamW

_LIMIT = 4 * 1024**2


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    epoch: int
    step: int

    def __post_init__(self) -> None:
        for n in (self.epoch, self.step):
            if type(n) is not int or not 0 <= n < 2**63:
                raise ValueError("Expected nonnegative signed 64-bit progress counters")


def _check(optimizer: Supported) -> None:
    if type(optimizer) not in (SGD, Adam, AdamW):
        raise TypeError("Expected a built-in SGD, Adam or AdamW optimizer")


def _json(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def _manifest(t: Tensor) -> dict[str, Any]:
    if t.dtype != np.uint8 or t.ndim != 1 or not 0 < t.size <= _LIMIT:
        raise ValueError("Invalid training manifest")

    try:
        data = json.loads(
            t.numpy().tobytes().decode(),
            object_pairs_hook=codec._unique,
        )
    except RecursionError as exc:
        raise ValueError("Excessive training manifest nesting") from exc

    return snapshots.fields(
        data,
        "format",
        "epoch",
        "step",
        "history",
    )


def save_training_checkpoint(
    model: Module,
    optimizer: Supported,
    path: str | Path,
    *,
    epoch: int,
    step: int,
) -> None:
    """Save model weights, optimizer history and completed training counters."""
    _check(optimizer)

    progress = TrainingProgress(epoch, step)

    history = optimizer.state_dict(
        named_parameters=model.named_parameters(),
    )

    tensors = {"model." + k: v for k, v in model.state_dict().items()}

    slots = history["slots"]

    for i, slot in enumerate(slots):
        if slot is None:
            continue

        if isinstance(optimizer, SGD):
            tensors[f"optim.{i}.momentum"] = Tensor(slot)

            slots[i] = "momentum"
        else:
            for key in ("first", "second"):
                tensors[f"optim.{i}.{key}"] = Tensor(slot[key])

            slots[i] = slot["step"]

    raw = _json(
        dict(
            format="tensorforge.training.v1",
            epoch=progress.epoch,
            step=progress.step,
            history=history,
        )
    )

    if len(raw) > _LIMIT:
        raise ValueError("Training manifest too large")

    tensors["manifest"] = Tensor(np.frombuffer(raw, dtype=np.uint8))

    codec.save(tensors, path)


def load_training_checkpoint(
    model: Module,
    optimizer: Supported,
    path: str | Path,
    *,
    max_bytes: int = codec._DEFAULT_BYTES,
) -> TrainingProgress:
    """Validate the model plan and optimizer history before restoring either."""
    _check(optimizer)

    tensors = codec._read(
        path,
        max_bytes,
        require_crc=True,
    )

    def take(key: str) -> Tensor:
        if key not in tensors:
            raise ValueError(f"Missing training tensor {key}")

        return tensors.pop(key)

    data = _manifest(take("manifest"))

    if data["format"] != "tensorforge.training.v1":
        raise ValueError("Unsupported training checkpoint")

    progress = TrainingProgress(
        data["epoch"],
        data["step"],
    )

    h = snapshots.fields(
        data["history"],
        "version",
        "optimizer",
        "config",
        "layout",
        "slots",
    )

    names = list(model.named_parameters())

    layout = snapshots.layout(optimizer, names)

    if h["optimizer"] != type(optimizer).__name__ or _json(h["layout"]) != _json(layout):
        raise ValueError("Optimizer or parameter layout mismatch")

    h["layout"] = layout

    config = h["config"]

    if not isinstance(optimizer, SGD):
        snapshots.fields(
            config,
            "lr",
            "betas",
            "eps",
            "weight_decay",
        )

        if type(config["betas"]) is not list:
            raise ValueError("Invalid beta coefficients")

        config["betas"] = tuple(config["betas"])

    slots = h["slots"]

    if type(slots) is not list or len(slots) != len(layout):
        raise ValueError("Invalid slot count")

    for i, marker in enumerate(slots):
        if marker is None:
            continue

        if isinstance(optimizer, SGD):
            if marker != "momentum":
                raise ValueError("Invalid SGD slot")

            slots[i] = take(f"optim.{i}.momentum").numpy()

        else:
            slots[i] = dict(
                step=marker,
                first=take(f"optim.{i}.first").numpy(),
                second=take(f"optim.{i}.second").numpy(),
            )

    weights = {k: take("model." + k) for k in modules._targets(model)}

    if tensors:
        raise ValueError("Unexpected training tensors")

    _, plan = modules.prepare(
        model,
        weights,
        strict=True,
    )

    optimizer.load_state_dict(
        h,
        named_parameters=names,
    )

    modules.apply(plan)

    return progress
