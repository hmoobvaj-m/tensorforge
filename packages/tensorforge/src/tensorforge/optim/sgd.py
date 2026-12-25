from collections.abc import Iterable
from math import isfinite
from typing import cast

import numpy as np

from tensorforge.nn import Parameter
from tensorforge.optim.optimizer import Optimizer
from tensorforge.tensor import NumericArray


class SGD(Optimizer):
    """SGD with coupled weight decay and optional classical or Nesterov momentum."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float,
        *,
        momentum: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
    ) -> None:
        if isinstance(lr, bool) or not isinstance(lr, (int, float, np.integer, np.floating)):
            raise TypeError("lr must be a real scalar")

        self._lr = float(lr)

        if not isfinite(self._lr) or self._lr < 0:
            raise ValueError("lr must be finite and nonnegative")

        if isinstance(momentum, bool) or not isinstance(momentum, (int, float, np.integer, np.floating)):
            raise TypeError("momentum must be a real scalar")

        self._momentum = float(momentum)

        if not 0 <= self._momentum < 1:
            raise ValueError("momentum must be in [0, 1)")

        if not isinstance(nesterov, bool):
            raise TypeError("nesterov must be a bool")

        if nesterov and self._momentum == 0:
            raise ValueError("Nesterov requires positive momentum")

        self._nesterov = nesterov

        if isinstance(weight_decay, bool) or not isinstance(
            weight_decay,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError("weight_decay must be a real scalar")

        self._weight_decay = float(weight_decay)

        if not isfinite(self._weight_decay) or self._weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")

        super().__init__(params)

        self._buffers: dict[int, np.ndarray] = {}

    @property
    def weight_decay(self) -> float:
        return self._weight_decay

    @property
    def nesterov(self) -> bool:
        return self._nesterov

    @property
    def momentum(self) -> float:
        return self._momentum

    @property
    def lr(self) -> float:
        return self._lr

    def step(self) -> None:
        """Validate every candidate before changing any parameter."""
        if self.lr == 0:
            return

        pending: list[tuple[Parameter, NumericArray]] = []

        buffers = self._buffers.copy()

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for param, grad in self._iter_gradients():
                if not np.isfinite(grad._data).all():
                    raise FloatingPointError("Nonfinite SGD gradient")

                work = grad._data.astype(np.float64)
                if self.weight_decay:
                    work += np.multiply(
                        param._data,
                        self.weight_decay,
                        dtype=np.float64,
                    )

                if self.momentum:
                    key = id(param)
                    previous = buffers.get(key)

                    velocity = work.copy()

                    if previous is not None:
                        velocity += self.momentum * previous

                    buffers[key] = velocity

                    if self.nesterov:
                        work += self.momentum * velocity
                    else:
                        work[...] = velocity

                work *= self.lr

                np.subtract(param._data, work, out=work)

                candidate = cast(NumericArray, work.astype(param.dtype, copy=False))

                if not np.isfinite(candidate).all():
                    raise FloatingPointError("Nonfinite SGD parameter")

                pending.append((param, candidate))

        for param, data in pending:
            param._replace_data(data, clear_grad=False)

        self._buffers = buffers
