import torch
from tensorforge import Tensor, nn


class Block(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


def test_nested_modes_match_pytorch() -> None:
    root, left, right, shared = Block(), Block(), Block(), Block()

    expected, a, b, common = (torch.nn.Module() for _ in range(4))

    root.left, root.right = left, right
    expected.left, expected.right = a, b

    left.layer = right.layer = shared
    a.layer = b.layer = common

    def compare() -> None:
        assert [(k, m.training) for k, m in root.named_modules()] == [
            (k, m.training) for k, m in expected.named_modules()
        ]

    root.eval()
    expected.eval()
    compare()

    left.train()
    a.train()
    compare()

    root.extra = Block()
    expected.extra = torch.nn.Module()
    compare()

    root.train(False)
    expected.train(False)
    compare()

    root.train()
    expected.train()
    compare()
