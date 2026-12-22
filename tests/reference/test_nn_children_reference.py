import pytest
import torch
from tensorforge import Tensor, nn


class Block(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


@pytest.mark.parametrize("unique", [True, False])
def test_diamond(unique: bool) -> None:
    root = Block()
    left = Block()
    right = Block()
    shared = Block()

    ref, a, b, common = (torch.nn.Module() for _ in range(4))

    shared.weight = nn.Parameter(2.0)

    common.weight = torch.nn.Parameter(torch.tensor(2.0))

    left.layer = right.layer = shared
    a.layer = b.layer = common

    root.left, root.right = left, right
    ref.left, ref.right = a, b

    assert list(dict(root.named_modules(remove_duplicate=unique))) == list(
        dict(ref.named_modules(remove_duplicate=unique))
    )

    assert list(dict(root.named_parameters(remove_duplicate=unique))) == list(
        dict(ref.named_parameters(remove_duplicate=unique))
    )
