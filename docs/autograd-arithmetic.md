# Arithmetic Differentiation Rules

## Overview

TensorForge supports reverse-mode differentiation of element-wise
arithmetic through local vector-Jacobian products.

Arithmetic rules are implemented in _grad_rules.py independently of
computational graph traversal.

## Supported Operations

| Operation | Forward | Left derivative | Right derivative |
|-----------|---------|-----------------|------------------|
| Addition | a + b | 1 | 1 |
| Subtraction | a - b | 1 | -1 |
| Multiplication | a * b | b | a |
| Division | a / b | 1 / b | -a / b^2 |
| Power | a^b | b * a^(b - 1) | a^b * log(a) |
| Negation | -a | -1 | Not applicable |

Each local derivative is applied to the incoming gradient.

These formulas apply within their respective mathematical domains.

## Operand Ordering

Differentiation rules distinguish mathematical left and right operands
from Python operator dispatch order.

Reflected operators preserve mathematical operand ordering.

Only gradient-tracked operands receive differentiation edges.

Derivatives associated with untracked operands are not evaluated.

## Numerical Types

Forward operations preserve NumPy's arithmetic promotion rules.

Saved numerical factors are converted to the forward output dtype.

Gradient contributions are restored to their parent shapes and converted
to the parent dtype before accumulation.

## Broadcasting

Arithmetic gradients support scalar, multidimensional, and empty tensor
operands.

Inverse broadcasting is performed by the existing autograd engine.

Expanded dimensions are reduced by summation.

## Division

The denominator derivative reuses the forward division result.

Instead of explicitly calculating the denominator squared, the pullback
computes the equivalent expression:

    -(gradient / denominator) * output

This avoids unnecessary denominator-square overflow in some numerical
configurations.

The rearrangement does not guarantee numerical stability for every input.

Division by zero follows NumPy's numerical error behavior.

## Exponentiation

The base derivative uses:

    exponent * base^(exponent - 1)

Zero exponents receive a zero local base derivative without evaluating
unnecessary negative powers.

Masked universal functions prevent invalid intermediate calculations.

The exponent derivative uses:

    output * log(base)

A negative base does not generally admit a real-valued derivative with
respect to a continuous exponent.

Undefined derivatives follow NumPy's numerical error policy.

A zero base with a nonnegative exponent receives a zero local exponent
derivative under the framework's selected boundary convention.

These conventions do not imply differentiability at every boundary point.

## Numerical Error Handling

TensorForge does not globally modify NumPy's numerical error settings.

Warnings, floating-point exceptions, infinity, and NaN are preserved
where applicable.

If backward propagation fails, persistent leaf gradients remain unchanged.

## Memory Ownership

Saved numerical factors may reference private tensor storage.

Pullbacks do not mutate their saved operands or incoming gradients.

Temporary arrays may be allocated during backward propagation.

Higher-order differentiation and in-place tensor mutation are unsupported.

## Verification

Arithmetic differentiation is verified through:

- Analytical derivative tests.
- Reflected operand tests.
- Constant operand tests.
- Finite-difference gradient checks.
- Mixed dtype tests.
- Broadcasting and empty tensor comparisons.
- Exponentiation boundary tests.
- Division overflow regression tests.
- Failed backward isolation tests.
- PyTorch differential testing.

## References

- PyTorch Autograd Mechanics:
  https://docs.pytorch.org/docs/stable/notes/autograd.html

- PyTorch Derivative Definitions:
  https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml

- NumPy Universal Functions:
  https://numpy.org/doc/stable/reference/ufuncs.html
