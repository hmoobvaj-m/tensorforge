# GELU and SiLU

## Public API

Both activation functions are available through Tensor methods,
functional operations and neural network modules.

    import tensorforge as tf
    from tensorforge import nn
    from tensorforge.nn import functional as F

    x = tf.Tensor([-2.0, 0.0, 2.0])

    x.gelu()
    x.gelu(approximate="tanh")
    x.silu()

    F.gelu(x)
    F.gelu(x, approximate="tanh")
    F.silu(x)

    nn.GELU()(x)
    nn.GELU(approximate="tanh")(x)
    nn.SiLU()(x)

## Gaussian Error Linear Unit

GELU multiplies the input by the standard normal cumulative
distribution function.

    GELU(x) = x * Phi(x)

The default implementation evaluates the Gaussian CDF using the
complementary error function available in the Python standard library.

    Phi(x) = 0.5 * erfc(-x / sqrt(2))

This formulation avoids cancellation in the negative tail.

## Approximate GELU

The tanh approximation uses vectorized NumPy operations.

    u = sqrt(2 / pi) * (x + 0.044715 * x**3)
    GELU(x) = 0.5 * x * (1 + tanh(u))

The approximation trades a small numerical error for reduced
Python-level execution overhead.

## Sigmoid Linear Unit

SiLU composes existing multiplication and sigmoid operations.

    SiLU(x) = x * sigmoid(x)

The autograd engine differentiates the composed operations using
their existing backward rules.

## Automatic differentiation

Exact GELU uses the analytical derivative of the Gaussian formulation.

Approximate GELU uses the derivative of the tanh approximation.

When gradient tracking is enabled, the local GELU derivative is
computed during graph construction and reused during backward passes.

SiLU relies on existing computation graph traversal and accumulation.

## Numerical stability

Float16 GELU inputs use float32 intermediate calculations.

The internal GELU gate calculation is bounded to [-40, 40] to avoid
overflow in the cubic approximation and Gaussian derivative.

The original linear multiplication factor is preserved.

The implementation targets finite floating-point inputs.

## Module semantics

Both modules preserve tensor shape and floating-point dtype.

Neither module registers parameters or buffers.

The GELU approximation mode is constructor configuration and is
excluded from state dictionaries.

## Performance considerations

Exact GELU invokes a scalar standard library function for each element.

The tanh approximation uses vectorized NumPy operations.

The exact implementation prioritizes a minimal dependency footprint
and numerical accuracy. Large workloads may benefit from a future
optimized numerical backend.

SiLU composition creates intermediate graph nodes that could be
optimized using a fused operation after profiling.

## Verification

Tests cover finite differences, extreme finite inputs, negative-tail
precision, configuration validation, repeated backward propagation,
dtype preservation, scalar tensors, empty tensors, multidimensional
inputs and PyTorch comparisons.
