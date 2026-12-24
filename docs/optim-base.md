# Optimizer base abstraction

## Purpose

The optimization package provides shared infrastructure for
algorithms that update neural network parameters.

The base optimizer manages parameter identity, ordering and
gradient lifecycle.

Concrete subclasses implement numerical updates.

## Public API

    from tensorforge import optim

    optim.Optimizer

Optimizer is an abstract base class.

Every concrete subclass implements `step()`.

## Parameter collection

The constructor accepts an ordered iterable of `nn.Parameter`
instances.

Supported inputs include lists, tuples, generators and the
iterator returned by `Module.parameters()`.

Construction consumes the iterable once and stores the original
parameter references in a tuple.

The public `params` property exposes that tuple.

Changes to the original collection do not alter optimizer
membership.

Parameter values remain owned by the model.

## Example

    from tensorforge import nn, optim

    class GradientInspector(optim.Optimizer):
        def step(self) -> None:
            for parameter, gradient in self._iter_gradients():
                print(parameter.shape, gradient.shape)

    model = nn.Linear(3, 2)

    optimizer = GradientInspector(model.parameters())

The example inspects gradients without updating parameters.

## Validation

Construction rejects:

- Empty parameter collections.
- Unordered set collections.
- Ordinary tensors.
- Objects that are not parameters.
- Duplicate parameter identities.

Validation does not modify parameter values or gradients.

## Shared parameters

Multiple module paths may reference the same parameter.

`Module.parameters()` deduplicates these references.

Explicit duplicate references passed to an optimizer raise
`ValueError`.

This prevents accidental repeated updates within a single
optimizer step.

## Parameter ordering

The optimizer preserves the order supplied by the caller.

Deterministic ordering supports reproducible iteration and
future optimizer state restoration.

Callers are responsible for providing deterministic iterables.

## Gradient lifecycle

Calling `zero_grad()` clears the accumulated gradients of every
managed parameter.

The operation delegates to `Tensor.zero_grad()`.

Repeated calls are supported.

Parameters outside the optimizer remain unchanged.

## Gradient selection

The protected `_iter_gradients()` method yields pairs containing
a parameter and its detached gradient.

Frozen parameters are skipped.

Parameters with missing gradients are skipped.

Computed zero gradients remain available to update algorithms.

This distinction is important for algorithms that maintain
momentum or other historical state.

## Gradient accumulation

The optimizer does not automatically clear gradients during
`step()`.

Training code controls when accumulated gradients are reset.

This supports gradient accumulation across multiple backward
passes.

## Parameter identity

The optimizer retains the original parameter objects.

Replacing a module parameter after optimizer construction does
not automatically change optimizer membership.

Reconstruct the optimizer when replacing managed parameter
objects.

## Autograd compatibility

Gradient inspection and gradient clearing do not replace
parameter data.

Future numerical update implementations must use the existing
version-aware parameter mutation mechanism.

This allows autograd to detect incompatible changes to values
required by an existing computation graph.

## Scope

This milestone establishes the optimizer contract.

Numerical update algorithms, learning rates, parameter groups,
optimizer state serialization and gradient clipping are separate
features.
