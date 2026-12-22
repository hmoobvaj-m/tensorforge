# Automatic Differentiation Core

## Overview

TensorForge implements reverse-mode automatic differentiation using
dynamic computational graphs.

NumPy provides numerical execution. TensorForge independently implements
graph construction, local differentiation rules, graph traversal, and
gradient accumulation.

PyTorch is restricted to independent reference testing.

## Module Responsibilities

- tensor.py exposes the public Tensor API and records graph edges.
- _autograd.py performs graph traversal and gradient accumulation.
- _grad_rules.py implements local arithmetic and transformation rules.

Graph traversal remains independent of operation-specific mathematics.

## Public API

Tensor exposes:

- requires_grad
- is_leaf
- grad
- backward()
- zero_grad()
- detach()

Gradient tracking is disabled by default.

Only supported real floating-point tensors may require gradients.

Gradient tracking cannot be modified after tensor construction through
the current public API.

## Computational Graph

Each differentiable operation creates edges to its tracked operands.

An edge contains a parent tensor and a pullback implementing a local
vector-Jacobian product.

Edges are immutable records.

Multiple edges may reference the same parent tensor. Each edge represents
an independent gradient contribution and must not be deduplicated.

Untracked operands do not receive gradient edges.

## Differentiation Rules

Supported arithmetic differentiation rules are documented in
autograd-arithmetic.md. See [transformation gradients](tensor-transformations.md#automatic-differentiation)
for shape and axis operations.

Operations without implemented differentiation rules must explicitly
reject gradient-tracked execution.

Untracked numerical operations preserve their existing behavior.

## Graph Traversal

The autograd engine constructs a dependency-first topological ordering
using iterative depth-first traversal.

Reverse traversal ensures that all downstream gradient contributions
are collected before a tensor propagates gradients to its parents.

The traversal assumes an acyclic graph constructed through the public
Tensor API.

## Backward Seeds

Zero-dimensional tensors support an implicit seed of one.

Non-scalar tensors require an explicit gradient tensor with matching
shape and dtype.

Explicit gradient tensors must not require gradient tracking.

Higher-order differentiation is not supported.

## Gradient Accumulation

Temporary gradients are maintained independently for each backward
invocation.

Persistent gradients are stored only on leaf tensors.

Repeated backward calls accumulate fresh derivatives into existing
leaf gradients.

The zero_grad method resets the persistent gradient to None.

Persistent gradient updates are applied only after backward propagation
completes successfully.

## Broadcasting

Gradient contributions are reduced to their original operand shapes.

Additional leading dimensions and expanded singleton dimensions are
summed during inverse broadcasting.

Gradients are converted to the parent dtype before accumulation.

## Storage Ownership

The grad property returns an independently owned, detached copy.

The detach method creates an independent tensor without graph history.

Saved numerical operands may reference internal tensor storage.

The public API does not support in-place numerical mutation.

Direct mutation of private storage is unsupported and may invalidate
saved forward values.

## Graph Lifecycle

Use with tf.no_grad(): for inference. Recording is context-local and
restored on exit. Explicit leaf construction honors requires_grad.
Existing graphs can still run backward inside the context.

backward() retains the graph by default for repeated accumulation.
backward(retain_graph=False) clears all reachable non-leaf edges after
a successful pass. Shared paths are also released. Run this only on
the last dependent loss or recompute the forward pass. Released tensors
retain their values and remain non-leaves. Detach to reuse as constants.
zero_grad() clears a leaf gradient independently of graph lifetime.

Concurrent backward on a shared graph and higher derivatives are unsupported.

## Numerical gradient checks

Tests compare float64 scalar objectives with central differences at
smooth inputs. Each coordinate costs two forward calls. Use explicit
subgradient tests at ties and avoid singularities.

## Numerical Errors

Backward calculations preserve NumPy's active numerical error policy.

Nonfinite gradients are not silently sanitized.

Invalid backward seeds are rejected before traversal.

## Verification

Autograd verification includes analytical derivatives, finite differences,
shared graphs, repeated backward execution, broadcasting, empty tensors,
storage ownership, failure isolation, deep graph traversal, and PyTorch
reference comparisons.

## References

- PyTorch Autograd Mechanics:
  https://docs.pytorch.org/docs/stable/notes/autograd.html

- Micrograd:
  https://github.com/karpathy/micrograd
