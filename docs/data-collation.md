# Default Batch Collation

TensorForge provides recursive batch collation for compatible
dataset samples.

The collator combines corresponding fields while preserving
their structure, numerical representation and existing tensor
gradient relationships.

## Public API

```python
from tensorforge.data import default_collate
```

The operation is also available through the data namespace.

```python
import tensorforge as tf

default_collate = tf.data.default_collate
```

## Tensor samples

```python
samples = [
    tf.Tensor([1.0, 2.0]),
    tf.Tensor([3.0, 4.0]),
    tf.Tensor([5.0, 6.0]),
]

batch = default_collate(samples)

assert batch.shape == (3, 2)
```

Existing TensorForge tensors are combined using differentiable
tensor stacking along axis zero.

## Classification samples

```python
samples = [
    (tf.Tensor([1.0, 2.0]), 0),
    (tf.Tensor([3.0, 4.0]), 1),
]

features, labels = default_collate(samples)

assert features.shape == (2, 2)
assert labels.shape == (2,)
assert labels.numpy().tolist() == [0, 1]
```

Tuple samples produce tuples of collated fields.

## Dictionary samples

```python
samples = [
    {
        "image": tf.Tensor([1.0, 2.0]),
        "label": 0,
        "filename": "cat.jpg",
    },
    {
        "image": tf.Tensor([3.0, 4.0]),
        "label": 1,
        "filename": "dog.jpg",
    },
]

batch = default_collate(samples)

assert batch["image"].shape == (2, 2)
assert batch["label"].shape == (2,)

assert batch["filename"] == [
    "cat.jpg",
    "dog.jpg",
]
```

Dictionary keys must match across samples.

The resulting dictionary follows the key order of the first
sample.

Different insertion orders in subsequent samples are supported.

## Nested structures

Dictionaries, lists and tuples may contain other supported
structures.

```python
samples = [
    {
        "target": {
            "label": 1,
            "valid": True,
        },
        "size": (640, 480),
    },
    {
        "target": {
            "label": 2,
            "valid": False,
        },
        "size": (800, 600),
    },
]

batch = default_collate(samples)

assert batch["target"]["label"].numpy().tolist() == [1, 2]
assert batch["target"]["valid"].numpy().tolist() == [True, False]

widths, heights = batch["size"]

assert widths.numpy().tolist() == [640, 800]
assert heights.numpy().tolist() == [480, 600]
```

## Type handling

| Sample field | Batched representation |
|---|---|
| Tensor | Stacked Tensor |
| Python int | Int64 Tensor |
| Python float | Float64 Tensor |
| Python bool | Boolean Tensor |
| Supported NumPy scalar | Tensor preserving dtype |
| Supported NumPy array | Tensor preserving dtype |
| Python string | Ordered list of strings |
| Tuple | Tuple of collated fields |
| List | List of collated fields |
| Dictionary | Dictionary of collated fields |

Python integers must be representable as signed 64-bit integers.

Corresponding fields must have compatible homogeneous types.

TensorForge tensors may include Parameter instances.

## NumPy arrays

```python
import numpy as np

samples = [
    np.zeros((3, 32, 32), dtype=np.float32),
    np.ones((3, 32, 32), dtype=np.float32),
]

batch = default_collate(samples)

assert batch.shape == (2, 3, 32, 32)
assert batch.dtype == np.float32
```

NumPy arrays must have matching shapes and dtypes.

TensorForge validates the resulting numerical dtype.

Object arrays, string arrays and unsupported numerical types
are rejected.

## Dataset integration

```python
from tensorforge.data import (
    BatchSampler,
    SequentialSampler,
    TensorDataset,
)

features = tf.Tensor(
    [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]
)

labels = tf.Tensor([0, 1, 0])

dataset = TensorDataset(features, labels)

batches = BatchSampler(
    SequentialSampler(dataset),
    batch_size=2,
)

for indices in batches:
    x, y = default_collate(dataset[i] for i in indices)

    assert x.shape[0] == len(indices)
    assert y.shape[0] == len(indices)
```

The collator consumes one finite collection of samples.

Dataset sampling and batch boundaries remain controlled by
their respective sampler implementations.

## Automatic differentiation

```python
x = tf.Tensor(
    [1.0, 2.0, 3.0],
    requires_grad=True,
)

batch = default_collate([x[2], x[0], x[2]])

loss = (batch**2).sum()

loss.backward()

assert x.grad is not None
assert x.grad.numpy().tolist() == [2.0, 0.0, 12.0]
```

Repeated tensor references preserve separate gradient paths.

The autograd engine accumulates their contributions.

Existing gradient recording contexts and version checks
remain applicable.

## Storage ownership

Batched tensors own independent storage.

The collator does not modify the supplied sample containers
or NumPy arrays.

Metadata strings retain their original order.

## Validation

| Condition | Exception |
|---|---|
| Empty batch | ValueError |
| Inconsistent field types | TypeError |
| Different dictionary keys | ValueError |
| Different sequence lengths | ValueError |
| Incompatible tensor shapes | ValueError |
| Incompatible tensor dtypes | TypeError |
| Incompatible NumPy shapes | ValueError |
| Incompatible NumPy dtypes | TypeError |
| Unsupported sample type | TypeError |

## Variable-length data

The default collator requires rectangular numerical data.

Object detection targets, variable-length sequences and
different image resolutions may require application-specific
collation policies.

The default implementation does not automatically pad,
truncate or discard annotations.

## Reference compatibility

Numerical values, supported dtypes and nested tensor gradients
are compared against PyTorch default collation.

TensorForge preserves tuple structures and applies strict
homogeneous field validation.

## Limitations

The default implementation supports finite, acyclic collections
of compatible samples.

Custom mapping classes, named tuples, automatic padding,
device placement and parallel loading are outside this
implementation.
