"""Combine compatible samples into a structured minibatch."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from tensorforge.tensor import Tensor, stack


def default_collate(batch: Iterable[Any]) -> Any:
    """Batch corresponding fields while preserving tensor gradient paths."""
    rows = list(batch)

    if not rows:
        raise ValueError("Cannot collate an empty batch")

    return _collate(rows)


def _collate(rows: list[Any]) -> Any:
    first = rows[0]

    if all(isinstance(x, Tensor) for x in rows):
        return stack(rows)

    kind = type(first)

    if any(type(x) is not kind for x in rows):
        raise TypeError("Inconsistent sample types within a field")

    if kind is dict:
        if any(x.keys() != first.keys() for x in rows):
            raise ValueError("Dictionary keys must match")

        return {key: _collate([x[key] for x in rows]) for key in first}

    if kind in (tuple, list):
        if any(len(x) != len(first) for x in rows):
            raise ValueError("Sequence lengths must match")

        fields = [_collate(list(column)) for column in zip(*rows, strict=True)]

        return tuple(fields) if kind is tuple else fields

    if kind is str:
        return rows

    if kind in (bool, int, float):
        dtype = {
            bool: np.bool_,
            int: np.int64,
            float: np.float64,
        }[kind]

        return Tensor(np.asarray(rows, dtype=dtype))

    if kind is np.ndarray or isinstance(first, np.generic):
        if any(x.dtype != first.dtype for x in rows):
            raise TypeError("NumPy dtypes must match")

        return Tensor(
            np.stack(
                rows,
                dtype=first.dtype,
            )
        )

    raise TypeError(f"Unsupported sample type: {kind.__name__}")
