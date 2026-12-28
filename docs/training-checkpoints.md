# Persistent training checkpoints

TensorForge training checkpoints store model state, optimizer history
and training progress in a single SafeTensors file.

## Saving

    import tensorforge as tf

    tf.save_training_checkpoint(
        model,
        optimizer,
        "training.safetensors",
        epoch=3,
        step=120,
    )

Save between completed optimization steps while training is paused.

Epoch and global step represent completed progress supplied by the
caller.

Both values must be nonnegative signed 64-bit integers.

## Loading

    model = build_model()

    optimizer = tf.optim.AdamW(model.parameters())

    progress = tf.load_training_checkpoint(
        model,
        optimizer,
        "training.safetensors",
    )

    print(progress.epoch)
    print(progress.step)

Reconstruct the same model architecture and optimizer kind before
restoration.

The optimizer must refer to parameters belonging to the supplied
model and preserve their original ordering.

Saved optimizer hyperparameters replace the constructor configuration
after successful validation.

## Supported optimizers

- SGD
- SGD with momentum
- SGD with Nesterov momentum
- Adam
- AdamW

Custom optimizer subclasses require an explicit serialization contract
and are currently unsupported.

## File organization

Version 1 uses a single SafeTensors file.

| Entry | Contents |
| --- | --- |
| manifest | UTF-8 JSON represented as a uint8 tensor |
| model.* | Parameters and persistent buffers |
| optim.*.momentum | SGD momentum buffers |
| optim.*.first | Adam first moments |
| optim.*.second | Adam second moments |

The manifest records the format identifier, epoch, global step,
optimizer kind, configuration, parameter layout and slot metadata.

The global training step is independent of per-parameter adaptive
optimization counters.

## Validation

The loader validates checkpoint integrity, manifest structure,
optimizer compatibility and model compatibility.

Model candidate arrays are prepared before optimizer restoration.

The model restoration plan is applied after optimizer validation and
restoration succeed.

Invalid checkpoint data is rejected before model mutation.

## Autograd

Successful restoration replaces model parameter values and persistent
buffers.

Parameter gradients are cleared during restoration.

Existing computation graphs depending on replaced tensor values become
stale.

Begin a new forward pass after restoring a checkpoint.

## Memory and resource limits

The default file read limit is 512 MiB.

The training manifest limit is 4 MiB.

The existing SafeTensors header and tensor-count limits also apply.

Use max_bytes to configure a larger read limit when loading a trusted
checkpoint.

Peak memory usage can exceed file size because validation and restoration
require independent arrays.

## Integrity

Training checkpoints require TensorForge CRC32 metadata.

The checksum covers tensor descriptors, numerical contents and the
training manifest.

CRC32 detects accidental corruption. It does not authenticate a file
or establish its origin.

The writer synchronizes a temporary file before replacing the destination.

## Model-only checkpoints

Existing model-only APIs remain available.

    tf.save(model.state_dict(), "weights.safetensors")

    model.load_state_dict(tf.load("weights.safetensors"))

Use model-only checkpoints when optimizer history is unnecessary.

## Reproducibility limitations

Training checkpoints currently omit

- Random number generator state.
- Dataset iterator position.
- Data sampler state.
- Module training and evaluation modes.
- Pending accumulated gradients.
- External scheduler state.
- Hardware-specific execution settings.

Restore these separately when required.

Exact cross-machine reproducibility also depends on compatible
numerical backends and execution environments.

## Related documentation

- [Model checkpoints](checkpoints.md)
- [Optimizer state dictionaries](optim-state-dict.md)
- [Module state](nn-module.md)
- [Adam](optim-adam.md)
- [AdamW](optim-adamw.md)
- [SGD](optim-sgd.md)
