"""Trainable affine layer."""

from math import sqrt

import numpy as np
from numpy.typing import DTypeLike

from tensorforge.nn import functional, init
from tensorforge.nn.module import Module
from tensorforge.nn.parameter import Parameter
from tensorforge.tensor import Tensor


class Linear(Module):
    """Map (*, in_features) to (*, out_features) with shared weights."""

    bias: Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        dtype: DTypeLike = np.float32,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()

        for n in (in_features, out_features):
            if type(n) is not int:
                raise TypeError("Feature counts must be integers")

            if n <= 0:
                raise ValueError("Feature counts must be positive")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool")

        dt = np.dtype(dtype)

        if dt not in (
            np.dtype("float16"),
            np.dtype("float32"),
            np.dtype("float64"),
        ):
            raise TypeError("Expected float16, float32 or float64")

        self.in_features = in_features
        self.out_features = out_features

        self.weight = Parameter(np.zeros((out_features, in_features), dtype=dt))

        self.register_parameter(
            "bias",
            Parameter(np.zeros(out_features, dtype=dt)) if bias else None,
        )

        self.reset_parameters(generator=generator)

    def reset_parameters(
        self,
        *,
        generator: np.random.Generator | None = None,
    ) -> None:
        """Draw fresh weights and optional bias while preserving parameter identity."""
        rng = np.random.default_rng() if generator is None else generator

        bound = 1 / sqrt(self.in_features)

        init.uniform_(
            self.weight,
            -bound,
            bound,
            generator=rng,
        )

        if self.bias is not None:
            init.uniform_(
                self.bias,
                -bound,
                bound,
                generator=rng,
            )

    def forward(self, x: Tensor) -> Tensor:
        return functional.linear(x, self.weight, self.bias)
