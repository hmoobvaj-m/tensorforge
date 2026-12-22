"""Explicit model parameters."""

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from tensorforge.tensor import Tensor


class Parameter(Tensor):
    """An independently owned floating-point leaf representing model state."""

    def __init__(
        self,
        data: ArrayLike | Tensor,
        *,
        dtype: DTypeLike | None = None,
        requires_grad: bool = True,
    ) -> None:
        values = data.numpy() if isinstance(data, Tensor) else data

        super().__init__(
            values,
            dtype=dtype,
            requires_grad=requires_grad,
        )

        if not np.issubdtype(self.dtype, np.floating):
            raise TypeError("Parameters require a floating-point dtype")
