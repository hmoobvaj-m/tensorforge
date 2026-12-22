# Neural Network Module

## Overview

Module is the abstract base class for callable neural network
components in TensorForge.

Subclasses implement forward computation while the base class
provides a consistent execution interface and local training state.

## Architecture

Module uses Python's abstract base class infrastructure to enforce
implementation of forward() before concrete subclasses can be
instantiated.

Subclasses providing a constructor must call super().__init__().

The base class manages:

- Initialization validation.
- Callable execution.
- Training and evaluation state.
- Forward argument forwarding.

Numerical operations remain the responsibility of Tensor.

Gradient recording and graph traversal remain responsibilities
of the autograd infrastructure.

## Execution Contract

Application code invokes model(...).

The __call__ method verifies initialization and delegates computation
to the subclass implementation of forward().

Subclasses define their own positional and keyword arguments.

Forward exceptions propagate to the caller.

Calling forward() directly bypasses execution checks and is discouraged.

## Training State

Modules begin in training mode.

train() enables training behavior.

train(False) and eval() enable evaluation behavior.

Both methods return the existing module instance.

The training property exposes the current execution mode.

Invalid training mode arguments are rejected before modifying state.

## Gradient Recording

Training mode and gradient recording are independent.

Evaluation permits gradient computation for applications such as
input sensitivity analysis and computer vision interpretability.

Use tf.no_grad() separately to disable recording of new operations.

Returning an existing tensor unchanged preserves its tracking flag.

## Current Scope

Training mode is local to each module.

Child module discovery, recursive mode propagation and serialization
are deferred. Parameter traversal is local.

## Local parameter registration

Assign a Parameter to a public attribute or call register_parameter.

Names must be public Python identifiers and cannot shadow existing
attributes or methods.

Use register_parameter("bias", None) to reserve an optional slot.

Assigning None to an existing slot preserves registration order.

Deleting a registered attribute frees its name.

Ordinary attributes remain unregistered.

## Storage and ownership

The registry stores names only. Parameter values live in instance
attributes.

Replacement preserves registration order. Deletion followed by
registration appends the name to the registry.

Use normal assignment and deletion. Direct dictionary edits are
unsupported.

## Parameter traversal

named_parameters() yields the first name per object in registration
order.

Use remove_duplicate=False to include aliases.

parameters() includes frozen weights and skips empty slots.

zero_grad() visits each distinct parameter once.

Complete iteration before modifying the registry.

## Shared parameters

Multiple attribute names may refer to the same Parameter object.

The autograd engine preserves all derivative contributions.

Parameter enumeration deduplicates by object identity by default.

Independent parameters with identical numerical values remain
distinct objects.

The initial forward contract returns a single Tensor.

## Verification

The module implementation is verified through:

- Abstract base class validation.
- Initialization validation.
- Positional and keyword argument forwarding.
- Training and evaluation transitions.
- Invalid mode rejection.
- Forward exception propagation.
- Independent instance state.
- Evaluation-mode image gradients.
- PyTorch affine model comparisons.
- Training and gradient recording combinations.

## Future Extensions

The callable execution interface provides a centralized location
for future framework-level instrumentation when needed.

Possible extensions include execution hooks, debugging support,
profiling, and device coordination.
