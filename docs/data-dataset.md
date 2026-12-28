# Dataset Base Abstraction

TensorForge provides a generic base class for finite datasets
that support integer indexing.

A dataset defines how individual samples are retrieved.
Sampling, batching, shuffling and collation are separate
responsibilities.

## Public API

```python
from tensorforge.data import Dataset
```

The dataset abstraction is also accessible through the
top-level data namespace.

```python
import tensorforge as tf

Dataset = tf.data.Dataset
```

## Implementing a dataset

Concrete datasets implement two methods.

- `__len__` returns the number of samples.
- `__getitem__` retrieves a sample by integer position.

```python
from tensorforge.data import Dataset


class ImageIndex(Dataset[tuple[str, int]]):
    def __init__(self, rows: list[tuple[str, int]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.rows[index]
```

## Random access

```python
images = ImageIndex(
    [
        ("cat.png", 0),
        ("dog.png", 1),
        ("bird.png", 2),
    ]
)

assert len(images) == 3
assert images[1] == ("dog.png", 1)
```

## Iteration

The base class provides lazy iteration in ascending index order.

```python
for path, label in images:
    print(path, label)
```

Each iterator maintains independent traversal state.

The iterator reads the dataset length when it first advances
and retrieves one sample at a time.

## Sample types

The generic sample type describes the value returned by
`__getitem__`.

Supported sample structures include the following.

- `Dataset[Tensor]`
- `Dataset[tuple[Tensor, int]]`
- `Dataset[tuple[Tensor, Tensor]]`
- `Dataset[dict[str, Tensor]]`
- `Dataset[tuple[str, int]]`

Datasets may also return custom structured records.

## Dataset contract

Concrete implementations must satisfy the following requirements.

- Return a nonnegative integer from `__len__`.
- Support positions from zero through `len(dataset) - 1`.
- Raise `IndexError` for unsupported positions.
- Keep the dataset length stable during an active traversal.
- Preserve the declared sample type.

Empty datasets are valid.

Negative indexing and slicing are optional implementation
capabilities.

## Lazy retrieval

The base class never materializes the entire dataset.

Concrete implementations determine when individual samples
are loaded, decoded or transformed.

This permits storage-backed datasets to retrieve individual
records without loading all sample data into memory.

The memory consumed by sample storage remains the responsibility
of the concrete implementation.

## Error propagation

An error encountered while reading a valid position propagates
to the caller.

Explicit bounded iteration prevents an unexpected `IndexError`
from silently shortening a training epoch.

## Autograd behavior

The dataset base class performs no tensor operations.

It does not detach samples, copy tensor storage, modify gradient
tracking or change computation graphs.

Concrete implementations are responsible for documenting any
sample transformations they perform.

## Separation of responsibilities

The dataset abstraction handles individual sample retrieval.

Future data infrastructure may provide separate components
for sampling, batching, collation and loading.

This separation allows the same dataset to be reused across
training, evaluation and inference workflows.
