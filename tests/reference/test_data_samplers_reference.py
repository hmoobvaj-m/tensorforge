import pytest
import torch
from tensorforge import Tensor
from tensorforge.data import RandomSampler, SequentialSampler, TensorDataset
from torch.utils.data import RandomSampler as TorchRandom
from torch.utils.data import SequentialSampler as TorchSequential


def test_sequential_matches_torch() -> None:
    values = list(range(7))

    assert list(SequentialSampler(TensorDataset(Tensor(values)))) == list(TorchSequential(values))


@pytest.mark.parametrize(
    ("replace", "count"),
    [
        (False, 4),
        (False, 7),
        (True, 19),
    ],
)
def test_random_contract(replace: bool, count: int) -> None:
    values = list(range(7))

    ours = RandomSampler(
        TensorDataset(Tensor(values)),
        replacement=replace,
        num_samples=count,
    )

    ref = TorchRandom(
        values,
        replacement=replace,
        num_samples=count,
        generator=torch.Generator().manual_seed(42),
    )

    assert len(ours) == len(ref) == count

    for ids in (list(ours), list(ref)):
        assert len(ids) == count
        assert set(ids) <= set(values)

        if not replace:
            assert len(set(ids)) == count
