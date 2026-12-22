import torch
from tensorforge import Tensor, nn


class Block(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


def test_state_paths_and_loading() -> None:
    m, child = Block(), Block()
    t, layer = torch.nn.Module(), torch.nn.Module()

    m.a = m.b = child
    t.a = t.b = layer

    child.weight = nn.Parameter(2.0)
    layer.weight = torch.nn.Parameter(torch.tensor(2.0))

    child.register_buffer("count", Tensor(1))
    layer.register_buffer("count", torch.tensor(1))

    child.register_buffer("cache", Tensor(3), persistent=False)
    layer.register_buffer("cache", torch.tensor(3), persistent=False)

    actual = m.load_state_dict(
        {"a.weight": Tensor(7.0), "extra": Tensor(0)},
        strict=False,
    )

    expected = t.load_state_dict(
        {"a.weight": torch.tensor(7.0), "extra": torch.tensor(0)},
        strict=False,
    )

    assert actual.missing_keys == tuple(expected.missing_keys)

    assert actual.unexpected_keys == tuple(expected.unexpected_keys)

    assert [(k, v.item()) for k, v in m.state_dict().items()] == [
        (k, v.item()) for k, v in t.state_dict().items()
    ]
