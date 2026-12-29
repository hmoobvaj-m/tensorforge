import numpy as np
import pytest
from tensorforge import Tensor
from tensorforge.data import EpochRandomSampler, TensorDataset


@pytest.mark.parametrize("epoch", [0, 1, 7])
def test_matches_numpy_child_stream(epoch: int) -> None:
    dataset = TensorDataset(Tensor(np.arange(37)))

    sampler = EpochRandomSampler(dataset, seed=123)

    sampler.set_epoch(epoch)

    child = np.random.SeedSequence(123).spawn(8)[epoch]

    expected = np.random.Generator(np.random.PCG64(child)).permutation(37)

    np.testing.assert_array_equal(
        list(sampler),
        expected,
    )
