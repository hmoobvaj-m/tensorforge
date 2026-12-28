from collections.abc import Iterator

import pytest
from tensorforge.data import BatchSampler, Sampler
from torch.utils.data import BatchSampler as TorchBatchSampler


class Fixed(Sampler[int]):
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[int]:
        return iter(self.ids)


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [0],
        [4, 1, 4, 2, 0],
        list(range(8)),
    ],
)
@pytest.mark.parametrize("size", [1, 3, 4, 10])
@pytest.mark.parametrize("drop", [False, True])
def test_matches_torch(ids: list[int], size: int, drop: bool) -> None:
    actual = BatchSampler(
        Fixed(ids),
        size,
        drop,
    )

    expected = TorchBatchSampler(
        ids,
        size,
        drop,
    )

    assert len(actual) == len(expected)
    assert list(actual) == list(expected)
