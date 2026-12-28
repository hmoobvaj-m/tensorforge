# Tensor Indexing

TensorForge supports basic integer indexing and slicing with
automatic differentiation.

Indexed results retain the source dtype and use independently
owned tensor storage.

## Integer indexing

```python
import tensorforge as tf

x = tf.Tensor([10.0, 20.0, 30.0])

assert x[0].item() == 10.0
assert x[-1].item() == 30.0
```

Selecting a single element returns a zero-dimensional Tensor.

The result remains compatible with tensor operations and
automatic differentiation.

## Basic slicing

```python
x = tf.Tensor([1.0, 2.0, 3.0, 4.0])

assert x[1:3].numpy().tolist() == [2.0, 3.0]
assert x[::2].numpy().tolist() == [1.0, 3.0]
assert x[::-1].numpy().tolist() == [4.0, 3.0, 2.0, 1.0]
```

Positive and negative strides are supported.

A zero stride raises ValueError.

## Multidimensional indexing

```python
x = tf.Tensor(
    [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ]
)

assert x[1, 2].item() == 6.0
assert x[:, 1].numpy().tolist() == [2.0, 5.0]
assert x[..., 0].numpy().tolist() == [1.0, 4.0]
```

## Dimension insertion

None introduces a dimension of size one.

```python
x = tf.Tensor([1.0, 2.0, 3.0])

assert x[None, :].shape == (1, 3)
assert x[:, None].shape == (3, 1)
```

## Empty selections

Empty selections preserve their resulting shape and dtype.

```python
x = tf.Tensor([1.0, 2.0])

assert x[1:1].shape == (0,)
```

## Automatic differentiation

The backward operation allocates a zero-filled gradient with
the original input shape and places the upstream gradient at
the selected positions.

```python
x = tf.Tensor(
    [10.0, 20.0, 30.0, 40.0],
    requires_grad=True,
)

loss = (x[1:3] ** 2).sum()

loss.backward()

assert x.grad is not None

assert x.grad.numpy().tolist() == [
    0.0,
    40.0,
    60.0,
    0.0,
]
```

## Overlapping selections

Multiple indexing operations may contribute gradients to the
same input position.

```python
x = tf.Tensor([1.0, 2.0, 3.0], requires_grad=True)

loss = x[:2].sum() + x[1:].sum()

loss.backward()

assert x.grad is not None
assert x.grad.numpy().tolist() == [1.0, 2.0, 1.0]
```

The autograd engine accumulates contributions from each path.

## Image cropping

A channel-first image can be cropped using basic slicing.

```python
import numpy as np

image = tf.Tensor(
    np.ones((3, 224, 224), dtype=np.float32),
    requires_grad=True,
)

crop = image[:, 32:192, 32:192]

assert crop.shape == (3, 160, 160)
```

Gradient propagation through the crop contributes only to
the selected image region.

## Storage ownership

Indexed tensors own independent storage.

Subsequent changes to a source parameter do not modify the
values stored in an existing indexed result.

Autograd version checks reject backward propagation when the
source parameter has changed since the forward operation.

## Gradient tracking

Indexing respects the current gradient recording context.

```python
x = tf.Tensor([1.0, 2.0], requires_grad=True)

with tf.no_grad():
    y = x[:]

assert not y.requires_grad
```

## Supported index types

- Python integers
- NumPy integer scalars
- Slices with integer or omitted bounds
- Tuples of supported indices
- Ellipsis
- None

Boolean indices, integer arrays, lists and floating-point
indices are rejected.

## Iteration

Tensor iteration remains explicitly disabled.

This prevents Python from implicitly treating an individual
tensor or parameter as a collection through the sequence
iteration fallback.

Datasets provide their own explicit iteration behavior.

## Limitations

Advanced indexing, Boolean masking and indexed assignment
are outside the current implementation.

Basic indexing uses independent storage and does not provide
shared-storage views.
