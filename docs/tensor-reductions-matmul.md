# Tensor Reductions and Matrix Multiplication

## Overview

TensorForge provides numerical reduction and matrix multiplication
operations through the Tensor public API.

Numerical computation delegates to NumPy while preserving TensorForge's
data type validation and independent storage ownership contracts.

## Supported Operations

| Operation | Responsibility |
|-----------|----------------|
| sum | Summation over selected axes |
| mean | Arithmetic mean over selected axes |
| max | Maximum value reduction |
| min | Minimum value reduction |
| matmul | Vector, matrix, and batched matrix multiplication |
| @ | Matrix multiplication operator |

## Reduction Axis Contract

Reduction methods accept an optional axis argument.

Supported axis configurations include:

- None to reduce all dimensions.
- An integer identifying a single dimension.
- A tuple of integers identifying multiple dimensions.
- An empty tuple to reduce no dimensions.

Negative axis indices are supported.

Duplicate and out-of-range axes are rejected.

Explicit integer axes are normalized into tuples before numerical
execution.

Scalar tensors do not have explicit reduction axes. Supplying an
integer axis for a scalar tensor raises ValueError.

## Keepdims

Reduction methods accept a keyword-only keepdims argument.

When keepdims is enabled, reduced dimensions retain a size of one.

This preserves dimensional compatibility with broadcasting operations
and prepares the framework for reduction gradients.

## Data Type Promotion

Reduction operations follow NumPy accumulation and promotion rules.

Summation may promote smaller integer and Boolean data types to
platform-sized integer representations.

Integer and Boolean arithmetic means produce floating-point results.

Floating-point accumulation follows NumPy precision semantics.

Maximum and minimum reductions preserve the input numerical type.

Explicit accumulation dtype overrides are outside the current API.

## Empty Tensors and Numerical Errors

Summation over an empty reduction sequence produces the additive
identity zero.

Arithmetic means over empty sequences produce NaN and follow NumPy
warning and floating-point error behavior.

Maximum and minimum operations reject empty reduction sequences.

Nonfinite numerical values are not silently removed or sanitized.

NumPy's active numerical error configuration remains unchanged.

## Matrix Multiplication

Matrix multiplication supports:

- Vector-vector dot products.
- Matrix-vector multiplication.
- Vector-matrix multiplication.
- Matrix-matrix multiplication.
- Batched matrix multiplication.
- Broadcasting across leading batch dimensions.

Operands must be TensorForge tensors.

Zero-dimensional operands are not supported.

The contracted dimensions must be compatible.

Incompatible matrix or batch dimensions raise ValueError.

Matrix multiplication follows NumPy data type promotion rules,
including its Boolean matrix multiplication semantics.

Boolean matrix multiplication is not equivalent to counting integer
products.

The matmul method and @ operator share the same numerical implementation.

## Storage Ownership

Reductions and matrix multiplication create independently owned
result tensors.

Input tensors are not modified.

The Tensor constructor preserves the existing contiguous CPU storage
contract.

## Automatic Differentiation

Sum broadcasts the upstream gradient over reduced axes. Mean also divides
by the number of elements per slice. Empty means preserve the forward
NumPy behavior and return an empty input gradient.

Max and min split each gradient equally among tied extrema. A NaN
extremum propagates NaN across its entire slice.

For Y = A @ B and upstream G, the two contributions are G @ B.T and
A.T @ G. Transpose only the final two axes. Promote vectors before the
products, remove synthetic dimensions, then let the engine sum over
broadcast batch axes.

## Verification

Numerical behavior is verified through:

- Unit tests with known mathematical results.
- Reduction axis and keepdims tests.
- Scalar and empty tensor tests.
- Data type promotion tests.
- NaN propagation tests.
- Storage ownership tests.
- Vector and matrix multiplication tests.
- Batch broadcasting tests.
- Invalid operand and shape tests.
- Differential testing against PyTorch.

## References

- NumPy Sum:
  https://numpy.org/doc/stable/reference/generated/numpy.sum.html

- NumPy Mean:
  https://numpy.org/doc/stable/reference/generated/numpy.mean.html

- NumPy Maximum Reduction:
  https://numpy.org/doc/stable/reference/generated/numpy.max.html

- NumPy Minimum Reduction:
  https://numpy.org/doc/stable/reference/generated/numpy.min.html

- NumPy Matrix Multiplication:
  https://numpy.org/doc/stable/reference/generated/numpy.matmul.html

- PyTorch Matrix Multiplication:
  https://docs.pytorch.org/docs/stable/generated/torch.matmul.html
