# Rectifiers

Tensor.relu() and Tensor.leaky_relu(a) are out-of-place floating-point operations.
The nn.functional wrappers and nn.ReLU and nn.LeakyReLU modules delegate to them.

At zero the backward multiplier is 0 for ReLU and a for Leaky ReLU.
The default slope is 0.01. The slope is configuration, outside state_dict().
Reconstruct it when restoring a model. Both modes produce the same values.

## Signal propagation

Run examples/signal_propagation.py with the project interpreter.

Each row measures the output and input gradient of a complete network prefix
using the same unit-RMS output seed. Values across depths are separate
backward passes.

The experiment measures signal scale, not classification accuracy.
