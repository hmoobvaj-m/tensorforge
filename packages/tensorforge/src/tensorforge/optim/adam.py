from collections.abc import Iterable
from typing import NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from tensorforge.nn import Parameter
from tensorforge.optim import _state as snapshots
from tensorforge.optim._validation import coefficient, nonnegative
from tensorforge.optim.optimizer import Optimizer
from tensorforge.tensor import NumericArray


class _State(NamedTuple):
    step: int
    first: NDArray[np.float64]
    second: NDArray[np.float64]


class _AdamBase(Optimizer):
    """Shared moment estimates, bias correction and candidate validation."""

    _decoupled: bool = False

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 0.001,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if not isinstance(betas, tuple) or len(betas) != 2:
            raise TypeError("betas must be a pair of coefficients")

        self._betas = (
            coefficient("beta1", betas[0]),
            coefficient("beta2", betas[1]),
        )

        self._lr = nonnegative("lr", lr)
        self._weight_decay = nonnegative("weight_decay", weight_decay)
        self._eps = nonnegative("eps", eps)

        if self._eps == 0:
            raise ValueError("eps must be positive")

        super().__init__(params)

        self._state: dict[int, _State] = {}

    @property
    def lr(self) -> float:
        return self._lr

    @property
    def betas(self) -> tuple[float, float]:
        return self._betas

    @property
    def eps(self) -> float:
        return self._eps

    @property
    def weight_decay(self) -> float:
        return self._weight_decay

    def state_dict(
        self,
        *,
        named_parameters: snapshots.Names = None,
    ) -> snapshots.Snapshot:
        config = dict(
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
        )

        slots: list[snapshots.Snapshot | None] = []

        for p in self.params:
            s = self._state.get(id(p))

            slots.append(
                None
                if s is None
                else dict(
                    step=s.step,
                    first=s.first.copy(),
                    second=s.second.copy(),
                )
            )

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
            "betas",
            "eps",
            "weight_decay",
        )

        candidate = _AdamBase(self.params, **config)

        for p, slot in zip(self.params, slots, strict=True):
            if slot is None:
                continue

            snapshots.fields(slot, "step", "first", "second")

            step = slot["step"]

            if not p.requires_grad or type(step) is not int or not 1 <= step < 2**63:
                raise ValueError("Invalid Adam step or frozen parameter")

            first = snapshots.array(slot["first"], p)
            second = snapshots.array(slot["second"], p)

            if np.any(second < 0):
                raise ValueError("Negative second moment")

            candidate._state[id(p)] = _State(
                step,
                first,
                second,
            )

        self._lr = candidate.lr
        self._betas = candidate.betas
        self._eps = candidate.eps
        self._weight_decay = candidate.weight_decay
        self._state = candidate._state

    def step(self) -> None:
        """Prepare independent candidates before publishing any updates."""
        if self.lr == 0:
            return

        b1, b2 = self.betas
        states = self._state.copy()
        pending: list[tuple[Parameter, NumericArray]] = []

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            for p, grad in self._iter_gradients():
                g = grad._data.astype(np.float64)

                if self.weight_decay and not self._decoupled:
                    g += np.multiply(
                        p._data,
                        self.weight_decay,
                        dtype=np.float64,
                    )

                if not np.isfinite(g).all():
                    raise FloatingPointError(f"Nonfinite {type(self).__name__} gradient")

                old = states.get(id(p))

                t = 1

                m = g.copy()
                m *= 1 - b1

                v = np.empty_like(g)
                np.square(g, out=v)
                v *= 1 - b2

                if old is not None:
                    t = old.step + 1
                    m += b1 * old.first
                    v += b2 * old.second

                states[id(p)] = _State(t, m, v)

                direction = (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + self.eps)

                if self._decoupled and self.weight_decay:
                    np.multiply(
                        p._data,
                        1.0 - self.lr * self.weight_decay,
                        dtype=np.float64,
                        out=g,
                    )
                    np.subtract(g, self.lr * direction, out=g)
                else:
                    np.subtract(p._data, self.lr * direction, out=g)

                data = cast(
                    NumericArray,
                    g.astype(p.dtype, copy=False),
                )

                if not np.isfinite(data).all():
                    raise FloatingPointError(f"Nonfinite {type(self).__name__} parameter")

                pending.append((p, data))

        for p, data in pending:
            p._replace_data(data, clear_grad=False)

        self._state = states


class Adam(_AdamBase):
    """Adam with bias correction and optional coupled weight decay."""


class AdamW(_AdamBase):
    """Adam with decoupled weight decay."""

    _decoupled: bool = True

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 0.001,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(
            params,
            lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
