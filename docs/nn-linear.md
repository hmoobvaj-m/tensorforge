# Linear layers

## Functional interface

nn.functional.linear(x, weight, bias) computes x @ weight.T + bias.

Weights have shape (out_features, in_features).

Optional bias has shape (out_features,).

Input shape (*, in_features) becomes (*, out_features).

Leading axes may be empty.

Operands must share a floating-point dtype.

## Module interface

nn.Linear owns the registered weight and optional bias parameters.

Feature counts are positive Python integers.

The default dtype is float32.

Supported parameter types are float16, float32 and float64.

## Initialization

Weight and optional bias use one random stream and uniform bounds
of plus or minus 1 / sqrt(in_features).

Pass a NumPy Generator to reproduce initialization.

reset_parameters preserves parameter identity, clears gradients
and invalidates previously tracked edges.

## Differentiation

For upstream gradient G, flatten the leading axes into rows
of X and G.

The input gradient is G @ W.

The weight gradient is G.T @ X.

The bias gradient is G.sum(axis=0).

Restore the original input shape for the input gradient.

TensorForge composes transpose, matrix multiplication and addition
to obtain these rules through automatic differentiation.

## State management

Weights and enabled biases participate in ordinary parameter
registration, state dictionaries and checkpoint serialization.

Disabling bias reserves an empty parameter slot.

Training and evaluation modes produce the same affine computation.

Use no_grad separately during inference.
