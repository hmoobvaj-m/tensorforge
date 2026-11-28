# Tensor Arithmetic

## Overview

TensorForge provides element-wise tensor arithmetic through Python's
numerical operator protocol.

Arithmetic operations delegate numerical computation to NumPy universal
functions while preserving TensorForge's storage and public API contracts.

## Supported Operations

- Addition
- Subtraction
- Element-wise multiplication
- True division
- Element-wise exponentiation
- Unary negation
- Reflected binary operations

Matrix multiplication, reductions, indexing, and automatic differentiation
are outside the current implementation scope.

## Operand Contract

Binary arithmetic supports:

- TensorForge tensors.
- Python Boolean, integer, and floating-point scalars.
- Supported NumPy numerical scalars.

Raw NumPy arrays must be explicitly converted into TensorForge tensors
before participating in arithmetic.

Unsupported operand types return NotImplemented where appropriate,
allowing Python to perform reflected operator dispatch.

## Operation Dispatch

Binary arithmetic methods delegate to a shared internal execution helper.

The helper validates operands, determines operand ordering, invokes the
corresponding NumPy universal function, and constructs a new Tensor.

Reflected operations preserve mathematical operand ordering.

## Broadcasting

Arithmetic follows NumPy broadcasting semantics.

Dimensions are compared from right to left. Dimensions are compatible
when they are equal or either dimension has size one.

Missing leading dimensions are treated as dimensions of size one.

Incompatible shapes raise ValueError.

## Data Type Promotion

TensorForge follows NumPy type-promotion rules.

Python scalar operands retain their scalar representation when passed
to NumPy to preserve NumPy's scalar-promotion behavior.

Result data types must belong to TensorForge's supported dtype set.

TensorForge does not guarantee identical promotion behavior to PyTorch.

## Numerical Error Handling

Numerical errors follow NumPy semantics and its active error policy.

Floating-point operations may produce infinity or NaN.

Integer arithmetic may overflow or wrap. Explicit scalar conversions
may raise OverflowError when values exceed the destination range.

TensorForge does not silently sanitize nonfinite values or modify the
global NumPy error configuration.

## Storage Ownership

Arithmetic operations create new tensors without modifying their inputs.

Results retain independently owned, contiguous CPU storage.

In-place operations and zero-copy execution are deferred until mutation
and ownership contracts have been formally established.

## NumPy Interoperability

Direct NumPy universal-function dispatch on TensorForge objects is
disabled.

Explicit conversion through Tensor construction or the numpy() method
remains supported.

This prevents unintended arithmetic outside TensorForge's operation
boundaries and prepares the framework for automatic differentiation.

## Verification

Arithmetic is validated through:

- Unit tests with known mathematical results.
- Reflected operand-order tests.
- Broadcasting and shape-compatibility tests.
- Data type promotion tests.
- Scalar and empty tensor tests.
- Numerical error and overflow tests.
- Input preservation tests.
- Differential testing against PyTorch.

## References

- Python Data Model:
  https://docs.python.org/3.12/reference/datamodel.html

- NumPy Universal Functions:
  https://numpy.org/doc/stable/reference/ufuncs.html

- NumPy Broadcasting:
  https://numpy.org/doc/stable/user/basics.broadcasting.html

- NumPy Data Type Promotion:
  https://numpy.org/doc/stable/reference/arrays.promotion.html
