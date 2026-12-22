import torch
from tensorforge import Tensor, nn


class Block(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


def test_buffer_paths_match_pytorch() -> None:
    root, child = Block(), Block()
    expected, layer = torch.nn.Module(), torch.nn.Module()

    root.a = root.b = child
    expected.a = expected.b = layer

    x, y = Tensor(2), torch.tensor(2)

    root.register_buffer("count", x)
    expected.register_buffer("count", y)

    child.register_buffer("alias", x)
    layer.register_buffer("alias", y)

    child.register_buffer("cache", Tensor(3), persistent=False)
    layer.register_buffer("cache", torch.tensor(3), persistent=False)

    child.register_buffer("empty", None)
    layer.register_buffer("empty", None)

    for recurse in (False, True):
        for dedup in (False, True):
            actual = root.named_buffers(
                recurse=recurse,
                remove_duplicate=dedup,
            )

            oracle = expected.named_buffers(
                recurse=recurse,
                remove_duplicate=dedup,
            )

            assert [(k, v.item()) for k, v in actual] == [(k, v.item()) for k, v in oracle]
