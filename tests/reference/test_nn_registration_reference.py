import pytest
import torch
from tensorforge import Tensor, nn


class Local(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


@pytest.mark.parametrize("unique", [True, False])
def test_registry(unique: bool) -> None:
    m = Local()
    ref = torch.nn.Module()

    for name, trainable in [
        ("weight", True),
        ("frozen", False),
    ]:
        setattr(
            m,
            name,
            nn.Parameter(2.0, requires_grad=trainable),
        )

        setattr(
            ref,
            name,
            torch.nn.Parameter(
                torch.tensor(2.0),
                requires_grad=trainable,
            ),
        )

    m.register_parameter("bias", None)
    ref.register_parameter("bias", None)

    m.alias = dict(m.named_parameters())["weight"]
    ref.alias = ref.weight

    actual = [(n, p.requires_grad) for n, p in m.named_parameters(remove_duplicate=unique)]

    expected = [(n, p.requires_grad) for n, p in ref.named_parameters(remove_duplicate=unique)]

    assert actual == expected
