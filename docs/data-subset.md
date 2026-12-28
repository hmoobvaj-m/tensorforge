# Dataset Subsets and Random Splitting

TensorForge provides index-based subsets and reproducible
dataset partitioning.

Both operations support finite Dataset implementations.

## Public API

```python
from tensorforge.data import Subset, random_split
```

The same operations are available through the data namespace.

```python
import tensorforge as tf

Subset = tf.data.Subset
random_split = tf.data.random_split
```

## Constructing a subset

```python
import tensorforge as tf

from tensorforge.data import Subset, TensorDataset

features = tf.Tensor(
    [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ]
)

labels = tf.Tensor([0, 1, 0, 1])

dataset = TensorDataset(features, labels)

subset = Subset(dataset, [3, 0, 2])

assert len(subset) == 3

sample, label = subset[0]

assert sample.numpy().tolist() == [7.0, 8.0]
assert label.item() == 1
```

## Index mapping

Subset positions map to positions in the immediate parent dataset.

| Subset position | Parent position |
|---|---|
| 0 | 3 |
| 1 | 0 |
| 2 | 2 |

The original dataset remains accessible through the dataset
property.

```python
assert subset.dataset is dataset
assert subset.indices == (3, 0, 2)
```

## Index ownership

The constructor copies and validates the supplied indices into
an immutable tuple.

Changes to an original index list do not modify an existing
subset.

```python
indices = [1, 3]

selected = Subset(dataset, indices)

indices.clear()

assert selected.indices == (1, 3)
```

## Negative indexing

Valid negative source positions are normalized during
construction.

```python
selected = Subset(dataset, [-1, 0])

assert selected.indices == (3, 0)
```

Negative positions are also supported during sample retrieval.

## Repeated positions

A manually constructed subset may intentionally repeat source
positions.

This supports repeated sampling and custom sample selection.

## Nested subsets

Subsets can be constructed from other subsets.

```python
outer = Subset(dataset, [3, 0, 2])

inner = Subset(outer, [2, 0])

assert inner.dataset is outer
assert inner.indices == (2, 0)
```

Nested retrieval resolves positions through each parent.

## Explicit partition sizes

```python
import numpy as np

from tensorforge.data import random_split

train, test = random_split(
    dataset,
    [3, 1],
    generator=np.random.default_rng(42),
)

assert len(train) == 3
assert len(test) == 1
```

Integer counts must be nonnegative and sum to the dataset length.

## Fractional partition sizes

```python
train, test = random_split(
    dataset,
    [0.75, 0.25],
    generator=np.random.default_rng(42),
)
```

Fractions must be finite values between zero and one.

Their sum must be approximately one within the configured
relative tolerance of 1e-7.

Integer and floating-point partition specifications cannot
be mixed.

## Fractional allocation

Fractional partition sizes use the largest remainder method.

The algorithm computes proportional quotas, takes their integer
portions and allocates remaining samples in descending order
of the fractional remainders.

Equal remainders are resolved in the original partition order.

| Samples | Fractions | Result |
|---|---|---|
| 100 | 0.8, 0.1, 0.1 | 80, 10, 10 |
| 11 | 0.8, 0.1, 0.1 | 9, 1, 1 |
| 3 | 0.0, 0.5, 0.5 | 0, 2, 1 |
| 7 | 0.5, 0.3, 0.2 | 4, 2, 1 |

Small datasets may produce empty partitions.

The rounding policy may differ from other frameworks.

## Reproducibility

Supply independently initialized NumPy generators with the
same seed to reproduce a partition using the same input order
and compatible random generator implementation.

```python
first = random_split(
    dataset,
    [3, 1],
    generator=np.random.default_rng(42),
)

second = random_split(
    dataset,
    [3, 1],
    generator=np.random.default_rng(42),
)

assert first[0].indices == second[0].indices
assert first[1].indices == second[1].indices
```

Reusing a generator advances its state across successful calls.

Omitting the generator creates a fresh independent generator.

Invalid partition requests are rejected before consuming
random permutation state.

## Partition integrity

Random splitting generates one permutation of the parent
dataset positions.

Each parent position appears exactly once across the resulting
partitions.

The operation does not inspect sample contents.

Duplicate records, related observations and repeated subject
identities require separate leakage controls.

## Storage and retrieval

Subset construction retains the parent dataset and stores
normalized integer positions.

No dataset samples are retrieved during subset construction
or random splitting.

Index storage scales linearly with the number of positions.

The parent dataset must maintain a stable length and ordering
for the lifetime of its subsets.

## Automatic differentiation

Sample retrieval delegates to the parent dataset.

TensorDataset samples therefore preserve their existing
autograd relationships.

Repeated sample retrieval can contribute gradients to the
same source tensor position.

## Validation

| Condition | Exception |
|---|---|
| Invalid parent dataset | TypeError |
| Invalid index type | TypeError |
| Out-of-range position | IndexError |
| Missing partition lengths | ValueError |
| Negative partition size | ValueError |
| Incorrect integer total | ValueError |
| Invalid fractions | ValueError |
| Mixed partition types | TypeError |
| Invalid generator | TypeError |

## Limitations

The current implementation provides uniform random partitioning.

Stratified splitting, group-aware splitting, chronological
partitioning and persistent split manifests are outside this
implementation.
