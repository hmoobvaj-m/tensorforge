# Stochastic gradient descent

## Purpose

Stochastic gradient descent updates model parameters using their
current accumulated gradients.

The implementation extends the shared Optimizer abstraction.

## Public API

    from tensorforge import optim

    optimizer = optim.SGD(model.parameters(), lr=0.01)

The constructor accepts an ordered iterable of parameters and
a finite, nonnegative learning rate.

## Mathematical definition

For each eligible parameter, SGD computes:

    parameter = parameter - learning_rate * gradient

The gradient is supplied by TensorForge automatic differentiation.

The same update supports individual examples, minibatches and
full-batch gradient descent.

The caller controls data sampling and batch construction.

## Training lifecycle

    optimizer.zero_grad()

    predictions = model(inputs)

    loss = criterion(predictions, targets)

    loss.backward(retain_graph=False)

    optimizer.step()

Each iteration computes a new forward pass using the updated
parameter values.

## Learning rate

The learning rate controls the magnitude of parameter updates.

A positive learning rate enables numerical updates.

A zero learning rate performs a no-op and preserves existing
parameter versions.

Negative and nonfinite learning rates are rejected.

Boolean learning rates are rejected.

## Parameter selection

SGD reuses the parameter collection and gradient selection rules
provided by Optimizer.

Frozen parameters are skipped.

Parameters without gradients are skipped.

Computed zero gradients remain eligible for processing.

## Gradient accumulation

Calling step does not clear gradients.

Multiple backward passes may accumulate gradients before an update.

Call zero_grad explicitly when starting a new accumulation cycle.

Repeated calls to step reuse available gradients until they are
cleared or changed.

## Parameter identity

An update changes the numerical storage of the original parameter.

The parameter object remains associated with the model and the
optimizer.

Existing module registration and parameter sharing remain intact.

## Numerical precision

Candidate updates use float64 intermediate arithmetic.

The final result is converted to the original parameter dtype.

This avoids intermediate overflow in lower-precision arithmetic
when the resulting parameter remains representable.

The conversion can introduce rounding consistent with the
destination dtype.

Updates that exceed the supported numerical range are rejected.

## Numerical validation

SGD rejects nonfinite gradients and nonfinite candidate values.

All candidate values are prepared before parameter replacement.

A numerical validation failure leaves the existing parameter
values and versions unchanged.

The implementation assumes single-threaded parameter mutation.

## Memory behavior

Preparing candidate updates requires temporary storage proportional
to the number of updated parameter elements.

Gradient retrieval also materializes detached gradient copies.

The current implementation prioritizes numerical validation and
predictable failure behavior.

## Autograd integration

Successful updates increment parameter versions through the
existing version-aware replacement mechanism.

Graphs depending on previous parameter versions become invalid.

Recompute the forward pass after a parameter update.

Existing initialization and checkpoint restoration operations
retain their gradient-clearing behavior.

## Reference verification

Reference tests compare parameter values and accumulated gradients
with PyTorch SGD across multiple optimization steps.

The reference suite covers float32 and float64 arithmetic using
dtype-appropriate numerical tolerances.

## Scope

This implementation provides plain SGD.

Momentum, Nesterov acceleration, weight decay, learning rate
scheduling and optimizer state serialization are separate
development milestones.
