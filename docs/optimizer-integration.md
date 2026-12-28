# Optimizer integration

TensorForge provides deterministic integration tests covering the
complete CPU training lifecycle.

## Running the educational example

From the repository root, execute

    uv run --no-sync python examples/optimizer_integration.py

The example trains a nonlinear XOR classifier using five optimizer
configurations.

- SGD
- SGD with momentum
- SGD with Nesterov momentum
- Adam
- AdamW

The network contains two fully connected layers separated by a Tanh
activation.

Training uses binary cross-entropy with logits and global gradient
norm clipping.

## Training interruption

Each optimizer runs for 50 optimization steps before saving a
temporary SafeTensors training checkpoint.

A new model is constructed using a different initialization seed.

The original model and restored model continue through step 200.

Final parameter values are compared using exact array equality.

Temporary checkpoints are removed automatically when execution
finishes.

## Reproducibility

The example uses deterministic CPU datasets and seeded initialization.

Learning rates differ between optimizers.

The results demonstrate training correctness and checkpoint
restoration. They do not establish comparative optimizer performance
or generalization to unseen data.

## Acceptance tests

Run the TensorForge integration tests with

    uv run --no-sync pytest tests/unit/test_optimizer_integration.py -q -W error

Run the PyTorch reference comparisons with

    uv run --no-sync pytest tests/reference/test_optimizer_integration_reference.py -q -W error

The reference dependency group must be installed for PyTorch
comparisons.

## Linear regression

A two-feature regression model learns a known linear relationship.

The resulting predictions are compared against analytical targets.

## Nonlinear classification

A multilayer classifier learns the XOR relationship using a Tanh
activation and binary cross-entropy with logits.

## Multiclass classification

A three-output classifier learns a deterministic three-class dataset
using cross-entropy loss.

The predicted class indices must match the expected labels.

## Gradient accumulation

The microbatch acceptance test compares a full batch with two
unequal microbatches.

Each microbatch mean loss is multiplied by its proportion of the
full dataset.

    weighted_loss = microbatch_mean * microbatch_size / total_size

Gradient clipping occurs after all microbatch backward passes and
before the optimizer step.

This preserves the intended full-batch mean reduction.

## Parameter ownership

Shared modules contribute gradients through every executed path.

Their parameters appear once in the optimizer collection.

Frozen and unused parameters retain their values and do not
initialize optimizer history.

## Checkpoint recovery

Tests save and restore training progress across independently
constructed models.

A subsequent checkpoint is deliberately corrupted to verify
integrity rejection.

Training then continues against an uninterrupted control.

## Numerical reference comparisons

Each optimizer configuration is compared with its PyTorch equivalent
over twelve optimization steps.

Both gradient norm clipping and gradient value clipping are tested.

The reference comparisons include

- Forward losses.
- Global gradient norms.
- Clipped gradient values.
- Updated parameter values.
- Coupled or decoupled weight decay.

## Equality policy

Exact equality is used for deterministic same-backend checkpoint
restoration.

Microbatch and cross-framework comparisons permit small floating-point
rounding differences.

## Related documentation

- [Optimizer base](optim-base.md)
- [SGD](optim-sgd.md)
- [Adam](optim-adam.md)
- [AdamW](optim-adamw.md)
- [Gradient clipping](gradient-clipping.md)
- [Optimizer state dictionaries](optim-state-dict.md)
- [Training checkpoints](training-checkpoints.md)
