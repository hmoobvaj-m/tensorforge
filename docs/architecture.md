# TensorForge Architecture

## Overview

TensorForge is a lightweight deep learning framework developed from first
principles to demonstrate mathematical foundations, computer vision concepts,
and maintainable software architecture.

## Architectural Principles

- Correctness before performance.
- CPU-first and hardware-independent development.
- Explicit computational graphs and gradient propagation.
- Separation of mathematical operations from execution backends.
- Minimal runtime dependencies.
- Reproducible development and experimentation.
- Independent numerical verification against established frameworks.
- Security by design.

## Initial Scope

The initial implementation uses NumPy for numerical storage and computation.

TensorForge implements its own tensor abstraction, automatic differentiation,
neural network layers, loss functions, and optimization algorithms.

PyTorch is restricted to reference testing and benchmarking. TensorForge must
not depend on PyTorch for its runtime implementation.

## Tensor Representation

The Tensor class provides the framework's public numerical representation.

Tensor storage is implemented using composition over NumPy arrays rather
than inheriting from NumPy's ndarray class.

### Storage Contract

- Tensors own their numerical storage.
- Construction copies externally supplied numerical data.
- Storage is contiguous and uses row-major memory layout.
- Public metadata is derived from the underlying storage.
- NumPy exports return independent copies.
- Scalar and empty tensors are supported.
- The initial implementation executes exclusively on the CPU.

### Data Types

TensorForge supports Boolean values, signed and unsigned integers, and
16-bit, 32-bit, and 64-bit floating-point values.

Data types are inferred using NumPy unless explicitly specified.

Unsupported source and target data types are rejected. Object arrays,
strings, complex numbers, structured data types, and extended-precision
floating-point types are excluded from the initial implementation.

Explicit numerical conversions follow NumPy conversion semantics and
may result in precision loss.

### Memory Ownership

Defensive copying prevents external arrays from unintentionally modifying
tensor storage.

This simplifies ownership semantics and prepares the framework for
automatic differentiation.

Zero-copy interoperability, views, and in-place operations require explicit
ownership and mutation contracts before they are introduced.

### Public API

The Tensor class is exported through the tensorforge package initializer.

Internal implementation details should remain independent of the public
import structure whenever practical.

## Backend Strategy

The initial computational backend is CPU-based.

CUDA and Intel XPU acceleration may be introduced after the CPU implementation
has been validated and profiling demonstrates a meaningful requirement.

Backend interfaces should emerge from demonstrated implementation needs,
rather than speculative abstractions.

## Verification Strategy

- Unit tests for mathematical operations.
- Tests for tensor construction, metadata, and storage ownership.
- Numerical gradient checking using finite differences.
- Forward and backward comparisons against PyTorch.
- Tests for broadcasting, shapes, numerical stability, and invalid inputs.
- Regression tests for identified defects.
- Reproducible performance benchmarks.

Reference tests must use equivalent numerical data types when comparing
TensorForge with external frameworks.

## Security Considerations

- Treat external datasets and model artifacts as untrusted.
- Do not execute arbitrary code during model deserialization.
- Validate shapes, data types, and externally supplied configuration.
- Reject unsupported tensor data types.
- Maintain reproducible dependency versions.
- Apply least-privilege permissions in continuous integration.

Tensor construction is an in-process numerical API, not a sandbox for
untrusted Python objects. External data parsing and resource limits must
be enforced at the appropriate application boundaries.

## Architectural Constraints

The framework must remain understandable, independently testable, and
maintainable without requiring an AI coding assistant.
