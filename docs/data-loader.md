# DataLoader

`DataLoader` coordinates sample selection, minibatch construction,
dataset indexing, and collation for finite datasets.

Loading is synchronous and occurs in the calling Python process.

## Basic usage

```python
import numpy as np

from tensorforge import Tensor
from tensorforge.data import DataLoader, TensorDataset

features = Tensor(np.arange(30, dtype=np.float32).reshape(10, 3))

labels = Tensor(np.arange(10, dtype=np.int64))

dataset = TensorDataset(features, labels)

loader = DataLoader(dataset, batch_size=4)

for inputs, targets in loader:
    print(inputs.shape, targets.shape)
```

The resulting batch shapes are:

```text
(4, 3) (4,)
(4, 3) (4,)
(2, 3) (2,)
```

## Configuration

| Argument | Default | Purpose |
| --- | --- | --- |
| `dataset` | Required | Finite TensorForge dataset |
| `batch_size` | `1` | Maximum samples per batch |
| `shuffle` | `False` | Enable randomized sampling |
| `sampler` | `None` | Supply an index sampling policy |
| `drop_last` | `False` | Discard incomplete final batches |
| `collate_fn` | `default_collate` | Combine retrieved samples |
| `generator` | `None` | NumPy generator for shuffling |

Only `dataset` and `batch_size` accept positional arguments.

## Architecture

The loader delegates ordering to a sampler and batch construction
to `BatchSampler`.

For each group of indices, the loader retrieves the corresponding
samples and passes them to the configured collation function.

This allows sampling, indexing, and collation to evolve independently.

## Sequential loading

Sequential loading visits dataset positions in ascending order.

```python
loader = DataLoader(dataset, batch_size=4)
```

Sequential traversal is useful for evaluation and inference when
the order of predictions must correspond to the dataset.

## Randomized loading

```python
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    generator=np.random.default_rng(42),
)
```

The built-in random sampler visits each position once per complete
traversal without replacement.

Successive traversals advance the supplied generator.

Two independently constructed loaders using generators initialized
with the same seed reproduce the same sampling sequence when
consumed identically.

Concurrent shuffled iterators share the configured generator.
Their sampling order depends on the order in which they are consumed.

## Incomplete batches

With ten samples and a batch size of four:

| Configuration | Batch sizes | Batch count |
| --- | --- | --- |
| `drop_last=False` | 4, 4, 2 | 3 |
| `drop_last=True` | 4, 4 | 2 |

Dropped samples are never retrieved from the dataset.

## Custom sampling

```python
from tensorforge.data import RandomSampler

sampler = RandomSampler(
    dataset,
    replacement=True,
    num_samples=100,
    generator=np.random.default_rng(42),
)

loader = DataLoader(
    dataset,
    batch_size=16,
    sampler=sampler,
)
```

The explicit sampler owns the sampling policy and random generator.

The loader uses the sampler length when calculating the number
of batches.

## Custom collation

A custom callable receives a list of samples and returns the
desired batch representation.

```python
def preserve_samples(samples):
    return list(samples)


loader = DataLoader(
    dataset,
    batch_size=4,
    collate_fn=preserve_samples,
)
```

Custom collation is useful for object detection, where individual
images may contain different numbers of bounding boxes.

## Lazy iteration

Constructing a loader does not retrieve samples.

Creating an iterator does not retrieve samples.

Each request for another batch retrieves only the samples needed
for that batch.

The underlying sampler determines the memory requirements for
index generation. Random permutations may require memory
proportional to the dataset length.

## Iterator ownership

Every call to `iter(loader)` creates a new generator with its
own traversal position.

The loader does not store a mutable batch cursor.

```python
first = iter(loader)
second = iter(loader)

first_batch = next(first)
another_first_batch = next(second)
```

Independent sequential iterators start at the beginning of
the dataset.

## Automatic differentiation

Default collation uses TensorForge tensor stacking.

```python
from tensorforge import Tensor
from tensorforge.data import DataLoader, TensorDataset

x = Tensor(
    [1.0, 2.0, 3.0, 4.0],
    requires_grad=True,
)

loader = DataLoader(
    TensorDataset(x),
    batch_size=2,
)

for (batch,) in loader:
    loss = (batch**2).sum()

    loss.backward(retain_graph=False)

assert x.grad is not None

print(x.grad.numpy())
```

Expected gradient:

```text
[2. 4. 6. 8.]
```

Repeated sample indices accumulate gradients into their original
tensor positions.

Custom collation functions are responsible for preserving gradient
connections when required.

## Validation

The loader rejects:

- Objects that do not implement the TensorForge Dataset abstraction.
- Invalid batch sizes.
- Non-boolean shuffle or drop-last settings.
- Non-callable collation functions.
- Explicit samplers combined with shuffling.
- Loader generators supplied without shuffling.
- Invalid sampler and random generator types.

An empty dataset produces zero batches with the built-in samplers.

Dataset indexing errors and collation errors propagate to the caller.

## Scope

The current implementation supports finite, indexable datasets
and synchronous single-process loading.

The dataset length should remain stable for the lifetime of the
built-in sampler.

Worker processes, background prefetching, pinned memory, and
distributed sampling are outside the current implementation.
