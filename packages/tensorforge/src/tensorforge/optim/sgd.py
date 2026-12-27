from collections.abc import Iterable
from typing import cast

import numpy as np

from tensorforge.nn import Parameter
from tensorforge.optim import _state as snapshots
from tensorforge.optim._validation import coefficient, nonnegative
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
        self._lr = nonnegative("lr", lr)
        self._momentum = coefficient("momentum", momentum)

        if not isinstance(nesterov, bool):
            raise TypeError("nesterov must be a bool")

        if nesterov and self._momentum == 0:
            raise ValueError("Nesterov requires positive momentum")

        self._nesterov = nesterov

        self._weight_decay = nonnegative("weight_decay", weight_decay)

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

    def state_dict(
        self,
        *,
        named_parameters: snapshots.Names = None,
    ) -> snapshots.Snapshot:
        config = dict(
            lr=self.lr,
            momentum=self.momentum,
            nesterov=self.nesterov,
            weight_decay=self.weight_decay,
        )

        slots = [self._buffers[id(p)].copy() if id(p) in self._buffers else None for p in self.params]

        return snapshots.pack(
            self,
            named_parameters,
            config,
            slots,
        )

    def load_state_dict(
        self,
        state: snapshots.Snapshot,
        *,
        named_parameters: snapshots.Names = None,
    ) -> None:
        config, slots = snapshots.unpack(
            self,
            state,
            named_parameters,
            "lr",
            "momentum",
            "nesterov",
            "weight_decay",
        )

        candidate = SGD(self.params, **config)

        for p, slot in zip(self.params, slots, strict=True):
            if slot is None:
                continue

            if not candidate.momentum or not p.requires_grad:
                raise ValueError("Unexpected momentum buffer")

            candidate._buffers[id(p)] = snapshots.array(slot, p)

        self._lr = candidate.lr
        self._momentum = candidate.momentum
        self._nesterov = candidate.nesterov
        self._weight_decay = candidate.weight_decay
        self._buffers = candidate._buffers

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
