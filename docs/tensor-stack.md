# Differentiable Tensor Stacking

TensorForge stacks equally shaped tensors along a newly
introduced axis.

The operation supports gradient propagation to any number of
differentiable input tensors.

## Public API

```python
import tensorforge as tf

a = tf.Tensor([1.0, 2.0, 3.0])
b = tf.Tensor([4.0, 5.0, 6.0])

result = tf.stack([a, b])

assert result.shape == (2, 3)
```

## Axis selection

The axis argument controls the location of the new dimension.

```python
result = tf.stack([a, b], axis=1)

assert result.shape == (3, 2)

assert result.numpy().tolist() == [
    [1.0, 4.0],
    [2.0, 5.0],
    [3.0, 6.0],
]
```

For an input rank of N, the output rank is N + 1.

Valid axes range from -(N + 1) through N, inclusive.

Negative axes are normalized relative to the output rank.

## Scalar tensors

```python
x = tf.Tensor(1.0)
y = tf.Tensor(2.0)

result = tf.stack([x, y])

assert result.shape == (2,)
assert result.numpy().tolist() == [1.0, 2.0]
```

## Single input

Stacking a single tensor inserts a dimension of size one.

```python
x = tf.Tensor([1.0, 2.0])

assert tf.stack([x]).shape == (1, 2)
assert tf.stack([x], axis=-1).shape == (2, 1)
```

## Iterable inputs

Lists, tuples and finite generators of tensors are supported.

```python
result = tf.stack(tf.Tensor(i) for i in range(4))

assert result.numpy().tolist() == [0, 1, 2, 3]
```

Input references are collected before validation and stacking.

The iterable must be finite.

## Shape requirements

All input tensors must have identical shapes.

No broadcasting is performed.

Empty dimensions are supported when all input shapes agree.

## Dtype requirements

All input tensors must have identical dtypes.

TensorForge preserves the input dtype in the output tensor.

Mixed-dtype stacking requires explicit conversion by the caller.

## Automatic differentiation

```python
a = tf.Tensor([1.0, 2.0], requires_grad=True)
b = tf.Tensor([3.0, 4.0], requires_grad=True)

batch = tf.stack([a, b])

loss = (batch**2).sum()

loss.backward()

assert a.grad is not None
assert b.grad is not None

assert a.grad.numpy().tolist() == [2.0, 4.0]
assert b.grad.numpy().tolist() == [6.0, 8.0]
```

Each differentiable input receives the corresponding selection
from the upstream gradient along the stacking axis.

## Repeated inputs

```python
x = tf.Tensor([1.0, 2.0], requires_grad=True)

batch = tf.stack([x, x, x])

batch.sum().backward()

assert x.grad is not None

assert x.grad.numpy().tolist() == [3.0, 3.0]
```

Each occurrence contributes its own gradient path.

The autograd engine accumulates contributions to shared parents.

## Mixed gradient requirements

Inputs may have different gradient tracking settings.

```python
x = tf.Tensor([1.0], requires_grad=True)
constant = tf.Tensor([2.0])

result = tf.stack([constant, x])

result.sum().backward()

assert x.grad is not None
assert constant.grad is None
```

Only inputs requiring gradients receive autograd edges.

Their original positions within the complete stack are
preserved.

## Gradient recording context

```python
with tf.no_grad():
    result = tf.stack([x, x])

assert not result.requires_grad
```

## Computer vision batches

```python
import numpy as np

images = [tf.Tensor(np.zeros((3, 224, 224), dtype=np.float32)) for _ in range(4)]

batch = tf.stack(images, axis=0)

assert batch.shape == (4, 3, 224, 224)
```

The leading dimension represents the number of images.

The remaining dimensions preserve the input channel, height
and width arrangement.

## Storage ownership

Stacked tensors own independent storage.

Changes to source parameters do not modify previously stacked
tensor values.

Existing autograd version checks reject backward propagation
through changed differentiable parents.

The current implementation constructs a temporary NumPy stack
before creating the independently owned Tensor.

## Validation

| Condition | Exception |
|---|---|
| Empty input collection | ValueError |
| Non-tensor input | TypeError |
| Incompatible shapes | ValueError |
| Incompatible dtypes | TypeError |
| Boolean axis | TypeError |
| Non-integer axis | TypeError |
| Axis outside output rank | IndexError |

## Reference verification

Forward values and gradients are compared against PyTorch
for compatible inputs.

The test suite includes scalar tensors, empty dimensions,
positive axes, negative axes and repeated parents.

Numerical gradient checking independently validates smooth
objectives containing the stack operation.

## Limitations

Automatic dtype promotion, concatenation, shared-storage
outputs and device placement are outside the current
implementation.
