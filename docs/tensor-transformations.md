# Tensor Transformations

## Overview

TensorForge provides shape and dimensionality transformations through the
Tensor public API.

Transformations delegate numerical storage manipulation to NumPy while
preserving TensorForge's independent storage ownership contract.

## Supported Operations

| Operation | Responsibility |
|-----------|----------------|
| reshape | Change tensor shape |
| transpose | Permute all tensor axes |
| T | Reverse the order of all axes |
| flatten | Collapse all dimensions into one |
| squeeze | Remove singleton dimensions |
| unsqueeze | Insert a singleton dimension |

## Shape Contract

Transformations preserve:

- Numerical element count.
- Numerical data type.
- Numerical values.
- Total numerical storage size.
- Independent storage ownership.

Transposition may change the logical ordering of numerical elements.

Scalar and empty tensors are supported.

## Reshape

Reshape accepts dimensions as variadic integer arguments.

Dimensions must be nonnegative or -1.

At most one dimension may use -1 to request automatic inference.

The resulting shape must contain the same number of numerical elements
as the original tensor.

Calling reshape without dimensions requests a zero-dimensional tensor
and requires exactly one numerical element.

Ambiguous inferred dimensions and incompatible shapes raise ValueError.

Reshaping follows row-major element ordering.

## Transpose

Transpose accepts a complete permutation of tensor axes.

Each original axis must appear exactly once.

Negative axis indices are supported.

Calling transpose without arguments reverses the order of all axes.

The T property delegates to transpose without arguments.

TensorForge transpose follows NumPy semantics and corresponds to
PyTorch permute rather than PyTorch transpose.

## Flatten

Flatten collapses all tensor dimensions into a one-dimensional tensor.

Flatten delegates to reshape(-1), avoiding duplicate implementation
logic.

Partial flattening is deferred until required by neural network modules.

## Squeeze

Squeeze removes dimensions whose size is one.

An optional integer or tuple of integers restricts removal to the
specified axes.

Without an axis argument, all singleton dimensions are removed.

Negative axis indices are supported.

TensorForge follows NumPy squeeze semantics. Explicitly selecting a
non-singleton axis raises ValueError rather than leaving it unchanged.

## Unsqueeze

Unsqueeze inserts a single dimension of size one at the specified axis.

Negative axis indices are supported.

The axis must support integer indexing.

Multiple-axis insertion is outside the current public API.

## Memory Ownership

NumPy may return shared-memory views when performing transformations.

TensorForge constructs a new Tensor from each transformation result.
The Tensor constructor establishes independent, contiguous CPU storage.

No transformation mutates its source tensor.

This deliberately prioritizes predictable ownership over zero-copy
performance.

Views and mutation tracking must be explicitly designed and validated
before shared storage is introduced.

## Automatic Differentiation

Each tracked transformation records one edge to its input. The pullback
needs only shape or axis metadata. It does not save an extra copy of the
input values or build a dense Jacobian.

Reshape, flatten, squeeze and unsqueeze preserve row-major element order.
Their pullback reshapes the incoming gradient to the original input shape.
Saving the concrete shape avoids inferring dimensions again for empty inputs.

Transpose moves elements between axes. If the forward permutation is
(2, 0, 1), the inverse is (1, 2, 0). For an image converted from HWC to
CHW, the backward pass moves each channel gradient back to its pixel.
The forward transpose validates axes before the inverse is built.
The T property uses the same rule with reversed axes.

Use distinct upstream values to test the permutation. An all-ones seed
cannot detect many ordering errors, especially when axes have equal sizes.

## Verification

Transformation behavior is verified through:

- Unit tests with known expected values.
- Shape and numerical storage invariants.
- Inverse transformation tests.
- Invalid shape and axis tests.
- Scalar and empty tensor tests.
- Internal storage ownership tests.
- Differential testing against PyTorch.

## References

- NumPy Reshape:
  https://numpy.org/doc/stable/reference/generated/numpy.reshape.html

- NumPy Transpose:
  https://numpy.org/doc/stable/reference/generated/numpy.transpose.html

- NumPy Squeeze:
  https://numpy.org/doc/stable/reference/generated/numpy.squeeze.html

- NumPy Expand Dims:
  https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html

- PyTorch Permute:
  https://docs.pytorch.org/docs/stable/generated/torch.permute.html
