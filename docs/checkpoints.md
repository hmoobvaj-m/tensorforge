# Tensor checkpoints

## Public API

Use tf.save(model.state_dict(), path) to export model state.

Use model.load_state_dict(tf.load(path)) to restore model state.

Create the destination directory first. Save between training steps.

## Format

The SafeTensors file stores dense CPU values in little-endian order.

Reconstruct the architecture separately. Gradients, computation graphs,
optimizers, training mode and temporary buffers are outside this format.

## Metadata and integrity

TensorForge writes version 1 metadata and a CRC32 over sorted tensor names,
dtype strings, shapes and values.

This detects accidental changes and cannot authenticate the source.

Standard SafeTensors files without these fields are accepted.

Only TensorForge-supported numerical types can be restored.

## Resource limits

The default file limit is 512 MiB.

Pass max_bytes to load for larger files.

Header and tensor count limits are 4 MiB and 50,000.

Encoding and decoding use multiple in-memory copies.

File size is not a process memory budget.

## File replacement

Writes use a synced temporary file in the destination directory followed by
atomic replacement.

Directory metadata is not synced for power-loss recovery.
