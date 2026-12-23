# Sequential

## Purpose

Sequential composes registered modules into an ordered computation.

Each child receives the tensor returned by the previous child.

The container accepts and returns a single Tensor.

## Positional construction

    from tensorforge import nn

    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

Positional children receive generated names such as layer_0 and layer_1.

These names preserve the public Python identifier requirements
of Module registration.

## Named construction

    model = nn.Sequential(
        {
            "input": nn.Linear(784, 128),
            "activation": nn.ReLU(),
            "output": nn.Linear(128, 10),
        }
    )

A supplied mapping determines registration and execution order.

Explicit names are preserved in hierarchical state dictionary keys.

## Architecture

Sequential extends Module and reuses its existing child registry.

The child registry is the authoritative source for execution order,
parameter discovery, recursive mode changes and checkpoint traversal.

The container does not maintain a separate list of registered layers.

Existing registration validation prevents invalid names, attribute
collisions and cyclic module graphs.

Every Sequential child must be an executable Module.

Optional child slots containing None are rejected.

## Execution

The forward method applies each registered occurrence in order.

An empty Sequential returns the original input tensor unchanged.

The container validates both its input and child outputs.

Branching computations and multiple-input models can be implemented
using custom Module subclasses.

## Shared modules

A module may appear in multiple execution slots.

Every registered occurrence participates in forward execution.

Parameter discovery deduplicates shared objects by default.

Repeated occurrences contribute to the same leaf parameter gradient.

State dictionaries preserve all registered paths.

Checkpoint restoration requires a compatible module structure.

## Container behavior

Sequential supports iteration, length, positive indexing and
negative indexing.

    first = model[0]
    last = model[-1]

    for layer in model:
        print(type(layer).__name__)

Indexing currently constructs a temporary tuple from registered
children.

Length is constant time. Positional lookup is linear time.

Forward execution traverses the registered children directly.

Slice indexing and indexed mutation are outside the initial API.

## Recursive behavior

The container inherits parameter traversal, buffer traversal,
training mode propagation, evaluation mode propagation, gradient
reset and state dictionary management from Module.

Nested containers require no specialized traversal logic.

## Verification

Unit tests cover positional and named construction, empty containers,
index validation, module replacement, deletion, cycle prevention,
shared parameter gradients and checkpoint restoration.

PyTorch reference tests compare forward results, input gradients and
parameter gradients for vector, matrix and batched sequence inputs.
