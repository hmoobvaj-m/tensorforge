import numpy as np
import pytest
import torch
from tensorforge import Tensor


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_reduction_matches_pytorch(name: str, axis: int | tuple[int, ...] | None, keepdims: bool) -> None:
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    actual = getattr(Tensor(data), name)(axis=axis, keepdims=keepdims)
    reference = torch.tensor(data)
    torch_name = {"max": "amax", "min": "amin"}.get(name, name)
    expected = getattr(torch, torch_name)(reference, dim=axis, keepdim=keepdims).numpy()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 2)), ((2, 3), (3, 4)), ((2, 1, 3, 4), (1, 3, 4, 2))],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matmul_matches_pytorch(
    left_shape: tuple[int, ...], right_shape: tuple[int, ...], dtype: type[np.floating]
) -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(size=left_shape).astype(dtype)
    b = rng.normal(size=right_shape).astype(dtype)
    actual = Tensor(a).matmul(Tensor(b))
    expected = torch.matmul(torch.tensor(a), torch.tensor(b)).numpy()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)
