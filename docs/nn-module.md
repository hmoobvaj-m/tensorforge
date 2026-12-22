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

Automatic parameter registration, child module discovery,
recursive mode propagation, and serialization are deferred to
subsequent milestones.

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
