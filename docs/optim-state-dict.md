# Optimizer state dictionaries

SGD, Adam and AdamW support independent in-memory optimizer snapshots.

Optimizer state includes configuration and optimization history.

Model parameters remain the responsibility of the module state
dictionary.

## Saving state

    weights = model.state_dict()

    history = optimizer.state_dict(
        named_parameters=model.named_parameters(),
    )

## Restoring state

    restored_model.load_state_dict(weights)

    restored_optimizer = optim.AdamW(
        restored_model.parameters(),
    )

    restored_optimizer.load_state_dict(
        history,
        named_parameters=restored_model.named_parameters(),
    )

The target optimizer must use the same optimizer family and parameter
ordering.

The saved optimizer configuration replaces the initial configuration
after successful validation.

## Snapshot schema

Version 1 includes five top-level fields.

| Field | Description |
| --- | --- |
| version | Snapshot schema version |
| optimizer | Concrete optimizer name |
| config | Optimizer hyperparameters |
| layout | Ordered parameter metadata |
| slots | Ordered optimizer history |

Unexpected or missing top-level fields are rejected.

## Parameter metadata

Each entry records the parameter name, shape, dtype and gradient
requirement.

The parameter name is optional.

Named snapshots verify parameter identity through names supplied by
the caller.

Unnamed snapshots require the caller to preserve semantic ordering.

Parameters with matching shapes and dtypes can otherwise be
indistinguishable.

## SGD state

SGD stores the learning rate, momentum coefficient, Nesterov setting
and weight decay coefficient.

Initialized momentum buffers are represented by independent float64
NumPy arrays.

Plain SGD has no momentum history.

## Adam and AdamW state

Adaptive optimizer snapshots contain learning rate, beta coefficients,
epsilon and weight decay.

Each initialized parameter slot contains three fields.

| Field | Description |
| --- | --- |
| step | Positive per-parameter optimization counter |
| first | Float64 first moment |
| second | Float64 second moment |

Step counters must be positive integers below 2**63.

Second moment values must be nonnegative.

Adam and AdamW snapshots cannot be interchanged.

## Lazy initialization

A parameter without initialized optimizer history has a None slot.

This preserves the distinction between parameters without previous
gradients and parameters with initialized zero-valued moments.

## Memory ownership

Optimizer arrays are copied when exporting a snapshot.

Arrays are copied again when loading a snapshot.

Consequently, modifying a previously returned state dictionary does
not modify live optimizer history.

Independent copies increase temporary memory requirements.

## Validation

Restoration validates the complete snapshot before publishing
configuration or optimizer history.

Validation includes

- Schema version.
- Optimizer type.
- Required and unexpected fields.
- Parameter count.
- Parameter ordering and optional names.
- Shape and dtype compatibility.
- Trainable and frozen parameter compatibility.
- Hyperparameter constraints.
- Optimizer array dimensions.
- Finite optimizer values.
- Nonnegative second moments.
- Adaptive optimization counters.

A rejected snapshot preserves previously committed optimizer state.

## Autograd

Loading optimizer history leaves model parameter values, gradients
and autograd versions unchanged.

Save at an optimization step boundary.

Clear gradients before starting a new batch.

## Persistence

State dictionaries are currently in-memory representations.

The existing model-only checkpoint API cannot persist optimizer
snapshots.

Persistent training checkpoint support is a separate milestone.

Do not deserialize untrusted Python pickle objects as optimizer
snapshots.

## Related documentation

- [Optimizer base](optim-base.md)
- [SGD](optim-sgd.md)
- [Adam](optim-adam.md)
- [AdamW](optim-adamw.md)
- [Module state](nn-module.md)
- [Checkpoints](checkpoints.md)
