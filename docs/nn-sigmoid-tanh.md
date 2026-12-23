# Sigmoid and Tanh

## Public API

TensorForge exposes smooth activation functions through Tensor methods,
functional operations, and parameter-free neural network modules.

    import tensorforge as tf

    from tensorforge import nn
    from tensorforge.nn import functional as F

    x = tf.Tensor([-2.0, 0.0, 2.0])

    x.sigmoid()
    x.tanh()

    F.sigmoid(x)
    F.tanh(x)

    nn.Sigmoid()(x)
    nn.Tanh()(x)

## Numerical stability

The sigmoid implementation computes z = exp(-abs(x)).

The numerator is 1 for nonnegative inputs and z for negative inputs.
Both branches use the denominator 1 + z.

This bounds the exponential argument above by zero and prevents
exponential overflow.

Expected underflow in the negative tail is handled locally.

Float16 sigmoid uses float32 intermediate computation and returns
the original input dtype.

Tanh delegates to NumPy's hyperbolic tangent implementation.

## Automatic differentiation

Both activation functions reuse their stored forward output.

For output y and upstream gradient g, the backward rules are:

- Sigmoid returns g * y * (1 - y).
- Tanh returns g * (1 - y * y).

The backward closures avoid recomputing transcendental functions.

## Precision and saturation

Finite-precision arithmetic can round activation outputs to their
saturation limits.

When this occurs, the computed derivative may become exactly zero.

Lower-precision floating-point formats generally reach saturation
earlier than higher-precision formats.

## Module semantics

Both modules preserve input shape and floating-point dtype.

Neither module registers parameters or buffers.

Training and evaluation modes produce equivalent forward values.
Gradient recording remains controlled by the autograd context.

## Verification

Unit tests cover extreme inputs, infinite limits, dtype preservation,
invalid input rejection, gradient accumulation and evaluation behavior.

Finite-difference checks verify the analytical derivatives.

PyTorch reference tests compare forward values and nonuniform
vector-Jacobian products across multiple input shapes.
