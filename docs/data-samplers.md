# Sequential and Random Samplers

TensorForge samplers generate dataset positions for training,
evaluation and inference.

Sampling policies are independent of sample storage, decoding,
transformation and collation.

## Public API

```python
from tensorforge.data import RandomSampler, Sampler, SequentialSampler
```

The sampler classes are also available through the data namespace.

```python
import tensorforge as tf

SequentialSampler = tf.data.SequentialSampler
RandomSampler = tf.data.RandomSampler
```

## Sampler abstraction

Sampler is a generic abstract base class.

Concrete implementations provide two methods.

- `__len__` returns the number of items per traversal.
- `__iter__` creates a new traversal.

Individual sample samplers produce integer positions.

The generic item type also allows future samplers to return
collections of positions.

## Constructing a dataset

```python
import numpy as np
import tensorforge as tf

from tensorforge.data import RandomSampler, SequentialSampler, TensorDataset

dataset = TensorDataset(tf.Tensor(np.arange(8)))
```

## Sequential sampling

```python
sampler = SequentialSampler(dataset)

assert len(sampler) == 8

assert list(sampler) == list(range(8))
```

Sequential sampling retrieves every position in ascending order.

It uses constant auxiliary memory.

## Random sampling

```python
sampler = RandomSampler(
    dataset,
    generator=np.random.default_rng(42),
)

indices = list(sampler)

assert len(indices) == 8
assert sorted(indices) == list(range(8))
```

The default random sampling policy visits each position once
during a complete traversal.

## Partial sampling

```python
sampler = RandomSampler(
    dataset,
    num_samples=4,
    generator=np.random.default_rng(42),
)

indices = list(sampler)

assert len(indices) == 4
assert len(set(indices)) == 4
```

Sampling without replacement rejects a requested count greater
than the dataset length.

This guarantees unique local positions within one traversal.

## Sampling with replacement

```python
sampler = RandomSampler(
    dataset,
    replacement=True,
    num_samples=100,
    generator=np.random.default_rng(42),
)

indices = list(sampler)

assert len(indices) == 100
assert all(0 <= index < len(dataset) for index in indices)
```

Each draw selects a position uniformly from the dataset.

Repeated positions are permitted.

The number of requested samples may exceed the dataset length.

## Sampling and data retrieval

Samplers produce positions without retrieving dataset samples.

```python
for index in SequentialSampler(dataset):
    (sample,) = dataset[index]
    print(sample.item())
```

Sample retrieval remains the responsibility of the dataset
and its consumer.

## Dataset size

The sampler captures the dataset length during construction.

The dataset must maintain a stable length while the sampler
is in use.

Construct a new sampler when the dataset length changes.

## Reproducibility

Independently initialized generators with the same seed produce
matching traversals under compatible NumPy implementations.

```python
first = RandomSampler(
    dataset,
    generator=np.random.default_rng(42),
)

second = RandomSampler(
    dataset,
    generator=np.random.default_rng(42),
)

assert list(first) == list(second)
```

Successive traversals use the current generator state.

An omitted generator creates an independent NumPy generator.

Sampler operations preserve the legacy global NumPy random state.

## Iterator behavior

Constructing a random sampler or creating its iterator does not
consume random draws.

Random generation begins when iteration advances.

Separate iterators maintain independent traversal cursors.

Iterators created from the same random sampler share its random
generator.

Interleaving their consumption can affect subsequent random
draws.

## Empty datasets

```python
empty = TensorDataset(tf.Tensor([]))

assert list(SequentialSampler(empty)) == []
assert list(RandomSampler(empty)) == []
```

Requesting a positive number of samples from an empty dataset
raises ValueError.

Explicitly requesting zero samples is valid.

## Subset compatibility

Samplers generate local positions in the supplied dataset.

```python
from tensorforge.data import Subset

subset = Subset(dataset, [7, 3, 5])

sampler = SequentialSampler(subset)

assert list(sampler) == [0, 1, 2]

values = [subset[i][0].item() for i in sampler]

assert values == [7, 3, 5]
```

A manually constructed subset may contain repeated parent
positions.

Unique subset positions can therefore resolve to the same
underlying sample.

## Memory behavior

Sequential sampling uses a range iterator.

Full random sampling without replacement generates a permutation.

Partial sampling without replacement delegates to NumPy choice.

Replacement sampling generates positions in blocks of at most
1,024 elements.

Incremental replacement consumption bounds temporary index
storage independently of the requested sample count.

Materializing the complete sampler with list still requires
memory proportional to the requested count.

## Autograd

Sampler implementations perform no tensor operations.

Gradient behavior remains determined by dataset retrieval and
subsequent tensor operations.

Repeated selections can contribute multiple gradient paths.

## Validation

| Condition | Exception |
|---|---|
| Invalid dataset | TypeError |
| Invalid replacement flag | TypeError |
| Invalid generator | TypeError |
| Boolean sample count | TypeError |
| Non-integer sample count | TypeError |
| Negative sample count | ValueError |
| Count exceeding Python length limits | ValueError |
| Positive draws from an empty dataset | ValueError |
| Oversized count without replacement | ValueError |

## Reference compatibility

Sequential ordering and supported random sampling contracts
are compared against PyTorch.

TensorForge uses NumPy random generators.

Identical numeric seeds across different frameworks do not
guarantee identical random permutations.

TensorForge permits empty traversals and enforces strict
uniqueness for sampling without replacement.

## Limitations

Weighted sampling, distributed sampling, batch formation and
explicit epoch-based reseeding are separate responsibilities.
