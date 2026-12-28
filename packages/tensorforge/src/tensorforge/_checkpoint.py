"""Bounded CPU tensor checkpoints using SafeTensors."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zlib import crc32

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load as decode
from safetensors.numpy import save as encode

from tensorforge.tensor import NumericArray, Tensor

_MAX_HEADER = 4 * 1024**2
_MAX_KEYS = 50_000
_DEFAULT_BYTES = 512 * 1024**2


def _key(name: str) -> None:
    if not isinstance(name, str) or not name or name == "__metadata__":
        raise ValueError("Expected a nonempty tensor name other than __metadata__")


def _checksum(arrays: Mapping[str, NumericArray]) -> str:
    value = 0

    for name in sorted(arrays):
        a = arrays[name]

        descriptor = json.dumps(
            [name, a.dtype.str, a.shape],
            separators=(",", ":"),
        )

        value = crc32(descriptor.encode(), value)
        value = crc32(a.ravel().view(np.uint8), value)

    return f"{value:08x}"


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)

    if len(obj) != len(pairs):
        raise ValueError("Duplicate checkpoint field")

    return obj


def _header(data: bytes) -> dict[str, str]:
    size = int.from_bytes(data[:8], "little")

    if not 0 < size <= min(_MAX_HEADER, len(data) - 8):
        raise ValueError("Invalid checkpoint header length")

    try:
        obj = json.loads(
            data[8 : 8 + size].decode(),
            object_pairs_hook=_unique,
        )
    except RecursionError as exc:
        raise ValueError("Excessive header nesting") from exc

    if not isinstance(obj, dict):
        raise ValueError("Invalid checkpoint header")

    meta = obj.pop("__metadata__", {})

    if not isinstance(meta, dict) or meta.get("tensorforge.version", "1") != "1":
        raise ValueError("Unsupported checkpoint metadata or version")

    if len(obj) > _MAX_KEYS:
        raise ValueError("Too many tensors")

    for name in obj:
        _key(name)

    return meta


def save(state: Mapping[str, Tensor], path: str | Path) -> None:
    """Replace a checkpoint only after the new file is written and synced."""
    if not isinstance(state, Mapping):
        raise TypeError("Expected a state mapping")

    arrays: dict[str, NumericArray] = {}

    for name, tensor in state.items():
        _key(name)

        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name}: expected Tensor")

        a = tensor.numpy()

        arrays[name] = a.astype(
            a.dtype.newbyteorder("<"),
            copy=False,
        )

    meta = {
        "tensorforge.version": "1",
        "tensorforge.crc32": _checksum(arrays),
    }

    data = encode(arrays, metadata=meta)

    _header(data)

    target = Path(path)

    with NamedTemporaryFile(
        dir=target.parent,
        delete_on_close=False,
    ) as tmp:
        tmp.write(data)
        tmp.flush()

        os.fsync(tmp.fileno())

        tmp.close()

        os.replace(tmp.name, target)


def load(
    path: str | Path,
    *,
    max_bytes: int = _DEFAULT_BYTES,
) -> dict[str, Tensor]:
    """Decode an in-memory snapshot of a bounded SafeTensors file."""
    return _read(path, max_bytes, require_crc=False)


def _read(
    path: str | Path,
    max_bytes: int,
    *,
    require_crc: bool,
) -> dict[str, Tensor]:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")

    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size

        if size > max_bytes:
            raise ValueError("Checkpoint exceeds max_bytes")

        data = stream.read(size + 1)

    if len(data) != size:
        raise ValueError("Checkpoint size changed during read")

    meta = _header(data)

    if require_crc and "tensorforge.crc32" not in meta:
        raise ValueError("Missing training checkpoint checksum")

    try:
        arrays = decode(data)
    except (SafetensorError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid or unsupported SafeTensors data") from exc

    if "tensorforge.crc32" in meta and meta["tensorforge.crc32"] != _checksum(arrays):
        raise ValueError("Checkpoint checksum mismatch")

    return {k: Tensor(v) for k, v in arrays.items()}
