# Model Parameters

## Overview

A Parameter is a Tensor leaf that explicitly identifies model state.

Gradient tracking defaults to true. A frozen parameter remains a
parameter. A tracked input or computed activation remains an ordinary
Tensor.

## Architecture

Parameter subclasses Tensor to reuse existing storage ownership,
numerical operations, automatic differentiation, and gradient
accumulation behavior.

The core tensor implementation remains independent of neural network
abstractions.

## Construction

Parameters accept array-like numerical data and existing tensors.

Parameter storage must use a supported floating-point dtype:

- float16
- float32
- float64

Integer initializers require an explicit floating-point target dtype.

Frozen parameters retain the same floating-point storage requirement.

## Storage Ownership

Parameters independently own their numerical storage.

Constructing a parameter from another tensor copies its numerical
values without inheriting graph history or accumulated gradients.

Reuse the same Parameter instance when intentional parameter sharing
is required.

## Automatic Differentiation

Parameters are leaf tensors.

Gradient tracking defaults to enabled and can be disabled explicitly
during construction.

Explicit parameter creation inside no_grad respects requires_grad.

Numerical operations performed inside no_grad do not record
computational graph edges.

Gradients accumulate using the existing autograd engine.

## Operation Results

Arithmetic, matrix multiplication, transformations, reductions,
detach operations, and gradient access produce ordinary Tensor
instances.

Intermediate numerical results must not automatically become model
parameters.

## Frozen Parameters

A frozen parameter participates in forward computation while
remaining excluded from gradient accumulation.

Other tracked operands continue to receive their gradients.

## Future Integration

Module registration, optimizer updates, serialization, and model
state management are separate responsibilities.

Direct modification of private tensor storage is unsupported.

Future optimizers must preserve parameter identity and establish safe
update semantics for existing computational graphs.

## Verification

The parameter implementation is verified through:

- Storage independence tests.
- Floating-point dtype validation.
- Leaf tensor construction tests.
- Computational history isolation.
- Gradient accumulation and reset.
- Frozen parameter behavior.
- Inference context behavior.
- PyTorch reference comparisons.
