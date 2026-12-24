from collections.abc import Iterable
from math import isfinite
from typing import cast

import numpy as np

from tensorforge.nn import Parameter
from tensorforge.optim.optimizer import Optimizer
from tensorforge.tensor import NumericArray


class SGD(Optimizer):
    """Plain stochastic gradient descent with a fixed learning rate."""

    def __init__(self, params: Iterable[Parameter], lr: float) -> None:
        if isinstance(lr, bool) or not isinstance(lr, (int, float, np.integer, np.floating)):
            raise TypeError("lr must be a real scalar")

        self._lr = float(lr)

        if not isfinite(self._lr) or self._lr < 0:
            raise ValueError("lr must be finite and nonnegative")

        super().__init__(params)

    @property
    def lr(self) -> float:
        return self._lr

    def step(self) -> None:
        """Validate every candidate before changing any parameter."""
        if self.lr == 0:
            return

        pending: list[tuple[Parameter, NumericArray]] = []

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for param, grad in self._iter_gradients():
                if not np.isfinite(grad._data).all():
                    raise FloatingPointError("Nonfinite SGD gradient")

                work = grad._data.astype(np.float64)
                work *= self.lr

                np.subtract(param._data, work, out=work)

                candidate = cast(NumericArray, work.astype(param.dtype, copy=False))

                if not np.isfinite(candidate).all():
                    raise FloatingPointError("Nonfinite SGD parameter")

                pending.append((param, candidate))

        for param, data in pending:
            param._replace_data(data, clear_grad=False)
