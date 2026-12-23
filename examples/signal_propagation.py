"""Compare forward and backward RMS across nested network prefixes."""

import numpy as np
from tensorforge import Tensor, nn


def run(method: str, slope: float) -> None:
    rng = np.random.default_rng(42)

    x = Tensor(
        np.random.default_rng(123).normal(size=(128, 256)),
        requires_grad=True,
    )

    y = x

    act = nn.ReLU() if slope == 0 else nn.LeakyReLU(slope)

    seed = Tensor(np.random.default_rng(74).choice([-1.0, 1.0], size=x.shape))

    print(f"\n{method} slope={slope}")
    print("depth   output RMS   input grad RMS    grad L2   output zeros   grad zeros")

    for depth in range(1, 13):
        layer = nn.Linear(
            256,
            256,
            bias=False,
            dtype=np.float64,
            generator=np.random.default_rng(depth),
        )

        w = layer.weight

        if method == "kaiming":
            nn.init.kaiming_normal_(w, a=slope, generator=rng)
        elif method == "xavier":
            nn.init.xavier_normal_(w, generator=rng)
        else:
            nn.init.normal_(
                w,
                std=1.0 if method == "large" else 0.01,
                generator=rng,
            )

        y = act(layer(y))

        x.zero_grad()
        y.backward(seed)

        grad = x.grad
        assert grad is not None

        a, g = y.numpy(), grad.numpy()

        print(
            f"{depth:5} {np.sqrt(np.mean(a * a)):12.4e} "
            f"{np.sqrt(np.mean(g * g)):16.4e}"
            f" {np.linalg.norm(g):10.3e} "
            f"{np.mean(a == 0):13.2%} {np.mean(g == 0):12.2%}"
        )


if __name__ == "__main__":
    for name in ("large", "small", "xavier", "kaiming"):
        for leak in (0.0, 0.01):
            run(name, leak)
