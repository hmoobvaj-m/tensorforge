# ModuleList

## Purpose

ModuleList stores registered child modules in positional order.

The parent module defines execution behavior.

ModuleList supports dynamic architectures, residual connections,
conditional execution and intermediate feature collection.

## Construction

    from tensorforge import nn

    layers = nn.ModuleList(
        [
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        ]
    )

Construction accepts an iterable of modules.

An empty ModuleList is valid.

## Public operations

    layers.append(nn.Sigmoid())

    layers.extend(
        [
            nn.Linear(10, 10),
            nn.Tanh(),
        ]
    )

    first = layers[0]
    last = layers[-1]

    layers[1] = nn.SiLU()

    del layers[-1]

    for layer in layers:
        print(type(layer).__name__)

Append and extend return the container.

## Architecture

Sequential and ModuleList share a private ordered-container base.

The shared implementation provides iteration, length and positional
lookup through the existing child registry.

No secondary collection of modules is maintained.

ModuleList preserves positional registration names such as layer_0
and layer_1.

Arbitrary registration names are rejected.

## Execution

ModuleList does not define a forward computation.

Direct invocation raises NotImplementedError.

A parent module can implement arbitrary execution patterns.

    for block in self.blocks:
        x = x + block(x)

## Mutation semantics

Indexed replacement preserves the current registration name.

Indexed deletion compacts subsequent registration names while
preserving the identity of surviving module objects.

Negative integer indices are supported.

Boolean indices are rejected.

Extension snapshots the supplied iterable before registration.
This supports self-extension and avoids modifying the collection
while consuming its own iterator.

A registration failure rolls back newly appended entries.

## Shared modules

A module can occupy multiple registered positions.

Iteration visits every position.

Parameter discovery deduplicates shared parameters by default.

Repeated execution accumulates gradient contributions into the
same underlying trainable parameters.

## Checkpoint compatibility

State dictionaries preserve positional registration names.

Deleting modules can change subsequent checkpoint keys.

Checkpoint restoration requires a compatible model structure.

Registration changes preserve surviving module identities.

## Complexity

Length is constant time.

Positional lookup uses linear time and temporary storage.

Deletion shifts subsequent module references and uses linear time.

Extension materializes its input iterable and performs normal
module registration and cycle validation for each entry.

## Current limitations

Slice indexing, insertion and pop operations are outside the
initial implementation.

Mutation during active iteration is unsupported.

Collection mutation does not update an already constructed optimizer.

## Verification

Tests cover construction, ordering, negative indices, replacement,
deletion, self-extension, invalid inputs, rollback, cycle prevention,
shared gradients, mode propagation and checkpoint restoration.

PyTorch reference tests compare residual computations, input
gradients and collection mutation behavior.
