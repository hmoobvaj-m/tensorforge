import inspect

import pytest
import tensorforge as tf
from tensorforge.data import Dataset


class Pairs(Dataset[tuple[str, int]]):
    def __init__(self, rows: list[tuple[str, int]]) -> None:
        self.rows = rows
        self.reads: list[int] = []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        self.reads.append(index)
        return self.rows[index]


def test_public_contract() -> None:
    assert tf.data.Dataset is Dataset
    assert inspect.isabstract(Dataset)
    assert Dataset.__abstractmethods__ == {"__len__", "__getitem__"}


def test_random_access() -> None:
    dataset = Pairs([("cat", 0), ("dog", 1)])

    assert len(dataset) == 2
    assert dataset[1] == ("dog", 1)
    assert dataset.reads == [1]


def test_empty_dataset() -> None:
    dataset = Pairs([])

    assert list(dataset) == []
    assert dataset.reads == []

    with pytest.raises(IndexError):
        _ = dataset[0]


def test_lazy_ordered_iteration() -> None:
    rows = [("cat", 0), ("dog", 1), ("owl", 2)]

    dataset = Pairs(rows)
    iterator = iter(dataset)

    assert dataset.reads == []

    assert next(iterator) == rows[0]
    assert dataset.reads == [0]

    assert list(iterator) == rows[1:]
    assert dataset.reads == [0, 1, 2]


def test_independent_iterators() -> None:
    dataset = Pairs([("cat", 0), ("dog", 1)])

    first = iter(dataset)
    second = iter(dataset)

    assert next(first) == next(second) == ("cat", 0)

    assert list(first) == list(second) == [("dog", 1)]

    assert list(dataset) == dataset.rows


def test_invalid_in_range_read_propagates() -> None:
    class Broken(Dataset[int]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> int:
            if index == 1:
                raise IndexError("missing sample")

            return index

    with pytest.raises(IndexError, match="missing sample"):
        list(Broken())
