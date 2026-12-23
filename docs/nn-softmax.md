# Softmax and LogSoftmax

## Public API

The Tensor, functional, and module interfaces support normalization
along a single integer axis.

    import tensorforge as tf
    from tensorforge import nn
    from tensorforge.nn import functional as F

    x = tf.Tensor([[2.0, 1.0, 0.1]])

    x.softmax(axis=1)
    x.log_softmax(axis=1)

    F.softmax(x, axis=1)
    F.log_softmax(x, axis=1)

    nn.Softmax(axis=1)(x)
    nn.LogSoftmax(axis=1)(x)

The default axis is -1.

Negative axes are supported. Boolean axes and noninteger axes
are rejected.

Scalar tensors accept axes 0 and -1.

## Numerical stability

Both operations subtract the maximum value within each normalization
group before exponentiation.

This ensures that exponential arguments remain nonpositive for finite
inputs.

Softmax divides shifted exponential values by their sum.

LogSoftmax subtracts the logarithm of the shifted exponential sum
directly from the shifted logits.

Direct LogSoftmax preserves finite log probabilities when the
corresponding probability would round to zero, provided the result
is representable in the output dtype.

## Automatic differentiation

Let p denote the probability distribution and g the upstream gradient.

Softmax:

    dx = p * (g - sum(g * p))

LogSoftmax:

    dx = g - p * sum(g)

All summations preserve the normalization dimension for broadcasting.

The backward implementation applies vector-Jacobian products directly.

For a normalization group of size n, the implementation uses linear
time and linear auxiliary storage.

A dense Jacobian would require quadratic storage.

## Floating-point precision

Float16 inputs use float32 internal computations for normalization
and backward reductions.

The public output and leaf gradient preserve the input dtype.

Expected exponential underflow is handled locally.

## Shape semantics

Both operations preserve the original tensor shape.

Empty tensors retain their original shape.

For image tensors arranged as NCHW, axis 1 normalizes across classes
independently at every spatial location.

## Module semantics

Neither module registers parameters or buffers.

The axis is constructor configuration and is excluded from state
dictionaries.

Training and evaluation modes produce equivalent forward values.

## Limitations

The numerical stability guarantees assume finite logits and
representable output values.

Positive infinity and entirely negative-infinite normalization groups
can produce undefined distributions.

## Verification

Tests cover extreme finite logits, normalization, shift invariance,
gradient conservation, scalar and empty inputs, float16 accumulation,
invalid axes, numerical gradient checks, and PyTorch comparisons.
