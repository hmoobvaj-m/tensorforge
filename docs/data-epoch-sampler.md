# EpochRandomSampler

`EpochRandomSampler` provides reproducible sampling without replacement
for finite datasets.

Each sampling order is derived from an explicit base seed and epoch.

## Basic usage

```python
import numpy as np

from tensorforge import Tensor
from tensorforge.data import EpochRandomSampler, TensorDataset

dataset = TensorDataset(Tensor(np.arange(10)))

sampler = EpochRandomSampler(dataset, seed=42)

for epoch in range(3):
    sampler.set_epoch(epoch)

    print(epoch, list(sampler))
```

Every complete traversal visits each dataset position exactly once.

## Configuration

| Argument | Requirement |
| --- | --- |
| `dataset` | Finite TensorForge dataset |
| `seed` | Nonnegative integer supplied by keyword |

The initial epoch is zero.

Both Python integers and NumPy integer scalars are accepted.

Boolean values are rejected.

## Public interface

| Member | Description |
| --- | --- |
| `seed` | Read-only base seed |
| `epoch` | Currently selected epoch |
| `set_epoch(epoch)` | Select the epoch for subsequent sampler iterators |
| `len(sampler)` | Number of dataset positions |
| `iter(sampler)` | Create a reproducible traversal |

## DataLoader integration

```python
from tensorforge.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=4,
    sampler=sampler,
)

for epoch in range(5):
    sampler.set_epoch(epoch)

    for (batch,) in loader:
        print(batch.numpy())
```

Select the epoch before beginning each loader traversal.

The sampler owns the ordering policy.

Do not supply `shuffle=True` or a loader-level random generator
when using an explicit epoch sampler.

## Random stream derivation

The implementation derives a NumPy child seed sequence using the
selected epoch as its spawn key.

```python
sequence = np.random.SeedSequence(
    sampler.seed,
    spawn_key=(sampler.epoch,),
)

generator = np.random.Generator(np.random.PCG64(sequence))
```

A fresh generator produces the permutation for every sampler iterator.

The sampler does not advance a shared generator or modify NumPy global
random state.

Explicitly selecting PCG64 defines the bit generator used by this
implementation.

## Reproducibility

Reusing a seed and epoch reproduces the same order under compatible
sampling implementations and numerical library versions.

```python
sampler.set_epoch(10)

original = list(sampler)

sampler.set_epoch(25)

other = list(sampler)

sampler.set_epoch(10)

assert list(sampler) == original
```

Different epochs derive separate random streams.

Distinct streams can produce identical permutations, particularly for
small datasets.

## Iterator ownership

A sampler iterator captures its ordering when `iter(sampler)` is called.

```python
sampler.set_epoch(0)

expected = list(sampler)

pending = iter(sampler)

sampler.set_epoch(1)

assert list(pending) == expected
```

Changing the epoch affects newly created sampler iterators.

The DataLoader retrieves its underlying sampler iterator lazily.
Set the epoch before consuming a new loader traversal.

## Checkpoint recovery

Training can resume directly at an epoch boundary when the original
base seed and next epoch are available.

```python
restored = EpochRandomSampler(
    dataset,
    seed=42,
)

restored.set_epoch(50)
```

There is no need to generate the preceding fifty permutations.

Applications must preserve the base seed and the intended next epoch
as part of their experiment configuration and training progress.

This sampler does not automatically change the training checkpoint
format.

## Dataset requirements

Dataset length and index-to-sample mapping should remain stable
between runs.

A changed dataset can invalidate reproducibility even when the same
seed and epoch are supplied.

Empty datasets produce no positions.

A dataset containing one sample always produces position zero.

## Validation

| Invalid configuration | Exception |
| --- | --- |
| Negative seed | `ValueError` |
| Negative epoch | `ValueError` |
| Non-integer seed | `TypeError` |
| Non-integer epoch | `TypeError` |
| Boolean seed or epoch | `TypeError` |
| Invalid dataset | `TypeError` |

An invalid epoch assignment preserves the previously selected epoch.

## Complexity

For a dataset containing N samples:

- Construction requires constant additional storage.
- Epoch selection requires no dataset traversal.
- Iteration generates a permutation containing N positions.
- Permutation generation requires linear time and storage.

Only dataset indices are shuffled.

Sample retrieval remains the responsibility of the dataset and loader.

## Reproducibility boundaries

Epoch-based sampling controls dataset ordering.

Complete training reproducibility additionally depends on model state,
optimizer state, dataset contents, numerical execution, and any other
sources of randomness.

Mid-epoch recovery requires tracking the current traversal position.

Randomized transformations require their own reproducibility policy.

Distributed sampling and multiprocessing are outside this implementation.
