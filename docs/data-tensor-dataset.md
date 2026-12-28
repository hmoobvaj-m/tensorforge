# TensorDataset

TensorDataset represents a finite collection of aligned tensors.

Each tensor contributes one field to every sample. The leading
dimension determines the number of samples in the dataset.

## Public API

```python
from tensorforge.data import TensorDataset
```

The class is also available through the TensorForge data namespace.

```python
import tensorforge as tf

TensorDataset = tf.data.TensorDataset
```

## Basic classification dataset

```python
import tensorforge as tf

from tensorforge.data import TensorDataset

features = tf.Tensor(
    [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]
)

labels = tf.Tensor([0, 1, 0])

dataset = TensorDataset(features, labels)

assert len(dataset) == 3

sample, label = dataset[1]

assert sample.numpy().tolist() == [3.0, 4.0]
assert label.item() == 1
```

## Single tensor

A dataset containing one tensor returns a one-element tuple.

```python
dataset = TensorDataset(features)

(sample,) = dataset[0]

assert sample.shape == (2,)
```

The consistent tuple representation simplifies downstream
sample processing.

## Multiple fields

Any positive number of aligned tensors may be supplied.

```python
weights = tf.Tensor([1.0, 0.5, 1.5])

dataset = TensorDataset(features, labels, weights)

sample, label, weight = dataset[1]

assert label.item() == 1
assert weight.item() == 0.5
```

Fields are returned in constructor order.

## Shape requirements

Every tensor must have at least one dimension.

All tensors must share the same leading dimension.

The remaining dimensions and dtypes may differ.

For example, the following shapes are compatible.

| Field | Shape |
|---|---|
| Images | (100, 3, 224, 224) |
| Labels | (100,) |
| Masks | (100, 224, 224) |
| Weights | (100,) |

Retrieving one sample removes the leading sample dimension
from each field.

## Empty datasets

Tensors with zero samples are supported.

```python
import numpy as np

dataset = TensorDataset(
    tf.Tensor(np.empty((0, 3))),
    tf.Tensor(np.empty((0,), dtype=np.int64)),
)

assert len(dataset) == 0
assert list(dataset) == []
```

Constructing a dataset without any tensors raises ValueError.

## Indexing

TensorDataset accepts Python integers and NumPy integer scalars.

Negative positions follow the underlying tensor indexing rules.

```python
dataset = TensorDataset(features, labels)

last_sample, last_label = dataset[-1]

assert last_label.item() == 0
```

Boolean indices, slices and advanced indices are rejected.

An out-of-range position raises IndexError.

## Iteration

TensorDataset inherits lazy, ordered iteration from Dataset.

```python
for sample, label in dataset:
    print(sample.numpy(), label.item())
```

Each iterator maintains independent traversal state.

## Storage ownership

The constructor retains references to the original tensors.

```python
dataset = TensorDataset(features, labels)

assert dataset.tensors[0] is features
assert dataset.tensors[1] is labels
```

The public tensors property returns the original tuple of
tensor references.

Individual samples are retrieved through native tensor indexing
and own independent storage.

Constructing the dataset does not duplicate the complete
underlying tensor collections.

## Automatic differentiation

Sample retrieval preserves the underlying autograd relationship.

```python
x = tf.Tensor(
    [
        [1.0, 2.0],
        [3.0, 4.0],
    ],
    requires_grad=True,
)

dataset = TensorDataset(x)

(sample,) = dataset[1]

loss = (sample**2).sum()

loss.backward()

assert x.grad is not None

assert x.grad.numpy().tolist() == [
    [0.0, 0.0],
    [6.0, 8.0],
]
```

Repeated retrieval of the same sample creates separate
computation paths whose gradients accumulate correctly.

Gradient recording respects the active no_grad context.

Existing autograd version checks apply when source parameters
change after sample retrieval.

## Validation

| Condition | Exception |
|---|---|
| No tensors supplied | ValueError |
| Non-tensor argument | TypeError |
| Scalar tensor | ValueError |
| Different sample counts | ValueError |
| Unsupported sample index | TypeError |
| Out-of-range sample index | IndexError |

## Limitations

TensorDataset is intended for aligned, in-memory tensor data.

Variable-length records and storage-backed image collections
can use custom Dataset implementations.

Sampling, shuffling, batching and collation remain separate
data pipeline responsibilities.
