import torch


def test_pytorch_autograd_reference() -> None:
    x = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)

    y = x**2 + 2 * x
    y.backward()

    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.tensor(8.0, dtype=torch.float64))
